"""Measure complete native sensor models on the local GPU before training."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open

from demosaic.precision import ieee_fp32
from demosaic.unified_backbone import DONORS, NativeSensorBackbone

WEIGHTS = {
    "nafx": "xrestormer-denoise.pth",
    "nafnet": "nafnet-sidd.pth",
    "restormer": "restormer-blind.pth",
    "xrestormer": "xrestormer-denoise.pth",
}
CALIBRATION = Path(".cache/unified-v10/local-evidence/circular-pupil-576.safetensors")
ROOT = Path(".cache/unified-v11")


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def initialize(family, device="cuda"):
    p = ROOT / WEIGHTS[family]
    if digest(p) != DONORS[family]:
        raise ValueError(f"Wrong pretrained RGB donor {p}")
    if digest(CALIBRATION) != "037b600b2847bffae3ef5df0df3bc12f2a4eb6b3d67ddc0a246b2f5873c6ba4b":
        raise ValueError("Unexpected radiometry calibration")
    weights = torch.load(p, weights_only=True, map_location="cpu")["params"]
    if family == "nafx":
        # New shallow layers and skip projections have one frozen initialization
        # in the hardware benchmarks, both ONNX/eager comparisons, and training.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(68154329)
            model = NativeSensorBackbone(family)
        model.backbone.load_attention_donor(weights)
    else:
        model = NativeSensorBackbone(family)
        model.backbone.load_state_dict(weights, strict=True)
    with safe_open(CALIBRATION, framework="pt") as f:
        meta = {k: f.metadata()[k] for k in ("sensor_radiometry", "electron_anchors")}
    model.set_radiometry(json.loads(meta["sensor_radiometry"]))
    model.set_electron_anchors(json.loads(meta["electron_anchors"]))
    return model.to(device=device, memory_format=torch.channels_last), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=WEIGHTS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shallow-blocks", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    model, _ = initialize(args.family)
    if args.shallow_blocks == 2:
        from demosaic.backbones.native_warm import configure

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(68154329)
            configure(model, shallow_blocks=2)
    colors = torch.tensor([[0, 1, 1, 2]], device="cuda")
    result = {
        "family": args.family,
        "shallow_blocks": args.shallow_blocks,
        "donor": DONORS[args.family],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "measurements": [],
        "calibration": digest(CALIBRATION),
        "sources": {
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path("src/demosaic/unified_backbone.py"),
                Path("src/demosaic/backbones/restormer.py"),
                Path("src/demosaic/backbones/native_nafnet.py"),
                Path("src/demosaic/backbones/native_nafx.py"),
            )
        },
        "timing": "single image, complete physical model, warmed eager, minimum of two repetitions",
        "lamp": "10x-white radiance clipped at detector saturation, 16x16 spot centered at (64,64)",
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)

    def record(**values):
        result["measurements"].append(values)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(values, flush=True)

    torch.manual_seed(17599)
    torch.backends.cudnn.benchmark = False
    for side in (192, 512, 1024):
        ref = torch.randn(1, 4, side // 2, side // 2, device="cuda") * 0.004 + 0.03
        model.set_noise(0.00045, 4e-7)
        predictions = {}
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                torch.cuda.reset_peak_memory_stats()
                start = []
                for i in range(3):
                    torch.cuda.synchronize()
                    t = perf_counter()
                    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                        y = model(ref, None, colors)
                    torch.cuda.synchronize()
                    start.append(perf_counter() - t)
                predictions[dtype] = y
                diff = y - predictions[torch.float32]
                record(
                    side=side,
                    dtype=str(dtype),
                    ms=1000 * min(start[1:]),
                    rms_vs_fp32=diff.square().mean().sqrt().item(),
                    max_gb=torch.cuda.max_memory_allocated() / 1e9,
                    finite=y.isfinite().all().item(),
                )
            if side == 1024:
                lamp = ref.clone()
                lamp[:, :, 28:36, 28:36] = 1.0
                for dtype in (torch.float32, torch.float16):
                    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                        delta = (model(lamp, None, colors) - predictions[dtype])[
                            ..., 512:768, 512:768
                        ] * 65535
                    record(
                        lamp_far_max_dn16=delta.abs().max().item(),
                        lamp_far_rms_dn16=delta.square().mean().sqrt().item(),
                        dtype=str(dtype),
                    )
    # The lamp test above retains the donor RGB head to exercise a nonzero
    # neural field. The actual optimizer initialization uses this zero head.
    tail = model.backbone.ending if args.family == "nafnet" else model.backbone.output
    torch.nn.init.zeros_(tail.weight)
    if tail.bias is not None:
        torch.nn.init.zeros_(tail.bias)
    for noisy in (False, True):
        model.set_noise(0.00045 if noisy else 0.0, 4e-7 if noisy else 0.0)
        x = torch.full((1, 4, 128, 128), 0.3, device="cuda")
        t = perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x, None, colors)
        (y - 0.29).abs().mean().backward()
        torch.cuda.synchronize()
        record(
            side=256,
            training_microbatch=1,
            noisy=noisy,
            forward_backward_seconds=perf_counter() - t,
            flat_rms=(y[..., 32:-32, 32:-32] - 0.3).square().mean().sqrt().item(),
            finite_grad=all(
                p.grad.isfinite().all().item() for p in model.parameters() if p.grad is not None
            ),
        )
        model.zero_grad(set_to_none=True)

    # Run exactly one effective batch at the progressive 256-pixel scale.
    model.set_noise(0.00045, 4e-7)
    x = torch.rand(4, 4, 128, 128, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = perf_counter()
    for _ in range(8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x, None, colors)
        (y.square().mean() / 8).backward()
    torch.cuda.synchronize()
    seconds = perf_counter() - t
    record(
        side=256,
        effective_batch=32,
        training_microbatch=4,
        seconds=seconds,
        images_per_second=32 / seconds,
        max_gb=torch.cuda.max_memory_allocated() / 1e9,
        scope="forward + backward, before optimizer, data already resident",
    )


if __name__ == "__main__":
    with ieee_fp32():
        main()
