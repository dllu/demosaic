"""Build and measure the fixed-shape FP16 neural portion of the sensor NAF candidate."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from demosaic.trt_inference import Engine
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

    def forward(self, x):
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
        logits = (q @ k.transpose(-1, -2)) * self.log_temperature.float().exp().clamp(max=32).to(
            x.dtype
        )
        mix = logits.softmax(-1) @ (v - v.mean(-2, keepdim=True))
        grid = (
            mix.reshape(b, h // 8, w // 8, heads, 8, 8, c // heads)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(b, c, h, w)
        )
        return x + self.project(grid)


class Graph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, sites, bands, metadata):
        return self.model.neural(sites, bands, metadata)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--build-only", action="store_true")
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
    identifier = dict(
        checkpoint=sha(a.checkpoint) if a.checkpoint else None,
        architecture=type(model).__name__,
        tile=a.tile,
    )
    if a.e4m3:
        from calibrate_native_e4m3 import apply_ranges

        apply_ranges(model, a.e4m3, identifier["checkpoint"])
        identifier["e4m3_calibration"] = sha(a.e4m3)
    identity = out / "graph.json"
    if identity.exists() and json.loads(identity.read_text()) != identifier:
        raise ValueError("The export directory belongs to another checkpoint or tile")
    if not identity.exists():
        if a.checkpoint and any((out / n).exists() for n in ("neural.onnx", "neural.plan")):
            raise ValueError("A preexisting unbound graph cannot be reused for trained weights")
        identity.write_text(json.dumps(identifier, indent=2) + "\n")
    t = a.tile
    if t < 128 or t % (128 if isinstance(model, PackedSensorNAF) else 64):
        p.error("Use an aligned window tile at least 128 pixels wide")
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
    onnx = out / "neural.onnx"
    if not onnx.exists():
        torch.onnx.export(
            network,
            inputs,
            str(onnx),
            input_names=["sites", "bands", "metadata"],
            output_names=["prediction"],
            opset_version=19 if a.e4m3 else 17,
            dynamo=False,
            do_constant_folding=True,
        )
    if a.export_only:
        return
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    plan = out / "neural.plan"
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
    names = ("sites", "bands", "metadata")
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
            [("prediction", torch.float16)],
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
        if a.e4m3:
            rec["e4m3_calibration"] = sha(a.e4m3)
        (out / "benchmark.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(rec, flush=True)


if __name__ == "__main__":
    main()
