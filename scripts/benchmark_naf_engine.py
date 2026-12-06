"""Build and measure the fixed-shape FP16 neural backbone of a unified sensor restorer."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from demosaic.trt_inference import Engine
from demosaic.unified_frame import FrameUnifiedGAT, WindowAttention
from demosaic.unified_inference import load_unified
from demosaic.unified_naf import SensorNAF
from fixed_qualitative import sha


class StaticAttention(nn.Module):
    """Equivalent native-window gather, including replicated halos, for static TensorRT export."""

    def __init__(self, source, side):
        super().__init__()
        self.qkv, self.project, self.log_temperature = (
            source.qkv,
            source.project,
            source.log_temperature,
        )
        self.heads = source.heads
        for border in (0, 2):
            size = 8 + border * 2
            origin = torch.arange(side // 8) * 8
            axis = (origin[:, None] + torch.arange(size) - border).clamp(0, side - 1)
            indices = axis[:, None, :, None] * side + axis[None, :, None, :]
            self.register_buffer(f"index{border}", indices.reshape(-1), persistent=False)

    def residual(self, x):
        q, k, v = self.qkv(x).chunk(3, 1)
        b, c, h, w = q.shape
        heads = self.heads

        def windows(t, index, side):
            return (
                t.flatten(2)
                .index_select(2, index)
                .reshape(b, heads, c // heads, (h // 8) * (w // 8), side**2)
                .permute(0, 3, 1, 4, 2)
            )

        q, k, v = (
            windows(q, self.index0, 8),
            windows(k, self.index2, 12),
            windows(v, self.index2, 12),
        )
        q = F.normalize(q.float(), dim=-1, eps=1e-5).to(x.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-5).to(x.dtype)
        logits = (q @ k.transpose(-1, -2)).float() * self.log_temperature.float().exp().clamp(max=32)
        mix = logits.softmax(-1).to(v.dtype) @ (v - v.mean(-2, keepdim=True))
        grid = (
            mix.reshape(b, h // 8, w // 8, heads, 8, 8, c // heads)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(b, c, h, w)
        )
        return self.project(grid)

    def forward(self, x):
        return x + self.residual(x)


class FloatEncoderConv(nn.Module):
    """Export a convolution with float operands and the original activation storage dtype."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        conv = self.conv
        with torch.autocast(x.device.type, enabled=False):
            bias = None if conv.bias is None else conv.bias.float()
            return conv._conv_forward(x.float(), conv.weight.float(), bias).to(x.dtype)


def use_float_convolutions(stage):
    for name, child in stage.named_children():
        if isinstance(child, nn.Conv2d):
            setattr(stage, name, FloatEncoderConv(child))
        else:
            use_float_convolutions(child)


class Graph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, sites, bands, metadata):
        return self.model.neural(sites, bands, metadata)[0]


class AttentionBackbone(nn.Module):
    """Export just the hidden U-Net branch. The head, native skip and RGB tail stay FP32."""

    def __init__(self, trunk, tile):
        super().__init__()
        self.down1, self.down2, self.down3 = trunk.m_down1, trunk.m_down2, trunk.m_down3
        self.m_up1, self.m_up2, self.up3 = trunk.m_up1, trunk.m_up2, trunk.m_up3
        self.residuals = nn.ModuleList(list(trunk.m_body.children())[:-1])
        self.attention = StaticAttention(trunk.m_body.get_submodule("nonlocal"), tile // 8)
        self.conditioner = getattr(trunk, "optical_conditioning", None)
        self.decoder = getattr(trunk, "optical_decoder", None)

    def forward(self, features, *conditioning):
        optics = conditioning[0] if self.conditioner is not None else None
        x2 = self.down1(features)
        if self.conditioner is not None:
            x2 = self.conditioner.modulate(x2, self.conditioner.half_scale(optics))
        x3 = self.down2(x2)
        if self.conditioner is not None:
            x3 = self.conditioner.modulate(
                x3, self.conditioner.quarter_scale(F.avg_pool2d(optics, 2))
            )
        x4 = self.down3(x3).float()
        y = x4
        for block in self.residuals:
            y = y + block.res(y.half()).float()
        low = y.half()
        # The native attention adds its projected residual to the FP32 body skip.
        y = y + self.attention.residual(low).float()
        x = self.up3((y + x4).half())
        if self.decoder is not None:
            return self.decoder(self, x, x3, x2, conditioning[-1])
        return self.m_up1(self.m_up2(x + x3) + x2)


def compare_frame_engine(trunk, engine, example, conditioning):
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for scale in (0.01, 0.25, 0.6):
            x = torch.randn_like(example, device="cuda", dtype=torch.float32) * scale
            priors = ("ideal", "nonzero") if conditioning else ("unconditioned",)
            for prior in priors:
                cues = {
                    name: (torch.zeros_like(t, device="cuda") if prior == "ideal"
                           else torch.rand_like(t, device="cuda"))
                    for name, t in conditioning.items()
                }
                native = trunk.hidden(
                    x, None, None, cues.get("optics"), cues.get("decoder_psf")
                ).float()
                args = (x.half(), *cues.values())
                diff = engine(*args)[0].float() - native
                rms = diff.square().mean().sqrt().item()
                signal = native.square().mean().sqrt().item()
                if not (signal > 0 and rms / signal < 0.0035):
                    raise ValueError(
                        f"Hidden engine failed native comparison at amplitude {scale} ({prior}): "
                        f"RMS {rms:.6g}, native RMS {signal:.6g}"
                    )
                rows.append(
                    dict(
                        std=scale,
                        optics=prior,
                        rms_trt=rms,
                        native_rms=signal,
                        max_trt=diff.abs().max().item(),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--fp32-first-encoder", action="store_true",
                   help="Use float convolution operands in the first sensor-frame encoder stage")
    p.add_argument(
        "--e4m3", type=Path, help="Bound hidden-pointwise E4M3 calibration from training data"
    )
    a = p.parse_args()
    if a.e4m3 and not a.checkpoint:
        p.error("Quantized weights require a calibrated checkpoint")
    torch.manual_seed(80479)
    torch.set_num_threads(4)
    out = a.directory
    out.mkdir(parents=True, exist_ok=True)
    from demosaic.unified_packed_naf import PackedSensorNAF

    if a.checkpoint:
        model = load_unified(a.checkpoint, sha(a.checkpoint), device="cpu")[0]
    else:
        model = (PackedSensorNAF() if a.packed else SensorNAF()).eval()
    frame = isinstance(model, FrameUnifiedGAT)
    if frame and not isinstance(model.backbone.m_body._modules.get("nonlocal"), WindowAttention):
        p.error("Only sensor-frame models with native window attention support this export")
    if frame and a.e4m3:
        p.error("E4M3 calibration is only supported on the sensor NAF graph")
    if a.fp32_first_encoder and not frame:
        p.error("--fp32-first-encoder requires a sensor-frame checkpoint")
    stem = "hidden" if frame else "neural"
    identifier = dict(
        checkpoint=sha(a.checkpoint) if a.checkpoint else None,
        architecture=type(model).__name__,
        tile=a.tile,
    )
    if a.fp32_first_encoder:
        identifier["first_encoder_convolutions"] = "float32"
    if a.e4m3:
        from calibrate_native_e4m3 import apply_ranges

        apply_ranges(model, a.e4m3, identifier["checkpoint"])
        identifier["e4m3_calibration"] = sha(a.e4m3)
    identity = out / "graph.json"
    if identity.exists() and json.loads(identity.read_text()) != identifier:
        raise ValueError("The export directory has a different checkpoint, tile or arithmetic policy")
    if not identity.exists():
        if a.checkpoint and any((out / n).exists() for n in (stem + ".onnx", stem + ".plan")):
            raise ValueError("A preexisting unbound graph cannot be reused for trained weights")
        identity.write_text(json.dumps(identifier, indent=2) + "\n")
    t = a.tile
    if t < 128 or t % (128 if isinstance(model, PackedSensorNAF) else 64):
        p.error("Use an aligned window tile at least 128 pixels wide")
    if frame:
        network = AttentionBackbone(copy.deepcopy(model.backbone), t).eval().half()
        if a.fp32_first_encoder:
            use_float_convolutions(network.down1)
        inputs = (torch.zeros(1, 64, t, t, dtype=torch.float16),)
        names, output = ("features",), "hidden"
        if network.conditioner is not None:
            inputs += (torch.zeros(1, 9, t // 2, t // 2, dtype=torch.float16),)
            names += ("optics",)
        if network.decoder is not None:
            inputs += (torch.zeros(1, 3, t, t, dtype=torch.float16),)
            names += ("decoder_psf",)
    else:
        stride = 16 if isinstance(model, PackedSensorNAF) else 8
        late = StaticAttention(model.attention, t // stride)
        with torch.no_grad():
            sample = torch.randn(1, 384, t // stride, t // stride)
            # Compare nonzero readouts even for initialization-only compute profiles.
            old = model.attention.project.weight.detach().clone()
            nn.init.normal_(model.attention.project.weight, std=0.01)
            torch.testing.assert_close(late(sample), model.attention(sample), atol=3e-6, rtol=1e-5)
            model.attention.project.weight.copy_(old)
        model.attention = late
        network = Graph(model).eval().half()
        inputs = (
            torch.zeros(1, 39, t, t, dtype=torch.float16),
            torch.zeros(1, 9, t, t, dtype=torch.float16),
            torch.zeros(1, 16, dtype=torch.float16),
        )
        names, output = ("sites", "bands", "metadata"), "prediction"
    onnx = out / (stem + ".onnx")
    if not onnx.exists():
        torch.onnx.export(
            network,
            inputs,
            str(onnx),
            input_names=list(names),
            output_names=[output],
            opset_version=19 if a.e4m3 else 17,
            dynamo=False,
            do_constant_folding=True,
        )
    if a.export_only:
        return
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    plan = out / (stem + ".plan")
    if not plan.exists():
        builder = trt.Builder(logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        net = builder.create_network(flags)
        parser = trt.OnnxParser(net, logger)
        if not parser.parse_from_file(str(onnx)):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        config = builder.create_builder_config()
        config.builder_optimization_level = 2
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 << 30)
        stream = builder.build_serialized_network(net, config)
        if stream is None:
            raise RuntimeError("TensorRT could not build the sensor backbone")
        plan.write_bytes(bytes(stream))
    if a.build_only:
        return
    runtime = trt.Runtime(logger)
    with torch.inference_mode():
        x = tuple(torch.randn_like(i, device="cuda") * 0.25 for i in inputs)
        y = network.cuda()(*x)
        runner = Engine(
            runtime,
            plan.read_bytes(),
            torch.device("cuda:0"),
            t,
            1,
            names,
            [(output, torch.float16)],
            input_dtype=torch.float16,
        )
        pred = runner(*x)[0]
        torch.cuda.synchronize()
        times = []
        for _ in range(10):
            start = time.monotonic()
            pred = runner(*x)[0]
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
        rec = dict(
            checkpoint=sha(a.checkpoint) if a.checkpoint else None,
            architecture=type(model).__name__,
            trt_version=trt.__version__,
            scope="static neural trunk only",
            tile=t,
            device=torch.cuda.get_device_name(),
            engine_sha256=sha(plan),
            onnx_sha256=sha(onnx),
            seconds=times,
            finite=bool(pred.isfinite().all()),
            rms_error=float((pred.float() - y).square().mean().sqrt()),
        )
        if frame:
            rec["inputs"] = list(names)
            rec["comparisons"] = compare_frame_engine(
                model.backbone.cuda(), runner, inputs[0], dict(zip(names[1:], inputs[1:], strict=True))
            )
        if a.e4m3:
            rec["e4m3_calibration"] = sha(a.e4m3)
        (out / "benchmark.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(rec, flush=True)


if __name__ == "__main__":
    main()
