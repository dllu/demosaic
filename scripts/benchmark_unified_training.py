"""Measure full unified-network AdamW steps on the same packed input shapes across GPUs."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from demosaic.unified_gat import UnifiedGAT, signed_gat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(681937)
    torch.set_float32_matmul_precision("high")
    model = UnifiedGAT().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0001, fused=True)
    model.set_noise(0.001, 0.000004)
    rows = []
    for size, batch in [(96, 16), (128, 16), (160, 8), (128, 32)]:
        h = size // 2
        raw = torch.rand(batch, 4, h, h, device="cuda")
        colors = torch.tensor([[0, 1, 1, 2]], device="cuda").expand(batch, -1)
        wb = torch.tensor([[1.8, 1.0, 1.6]], device="cuda").expand(batch, -1)
        field = torch.randn(batch, 4, size, size, device="cuda") * 0.3
        truth = signed_gat(torch.rand(batch, 3, size, size, device="cuda"), model.shot, model.read)
        durations = []
        for repeat in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(raw, None, colors, wb, lens_offsets=field, return_gat=True)
                (pred - truth).square().mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) / 10)
        median = statistics.median(durations[1:])
        rows.append(
            {
                "sensor_side": size,
                "batch": batch,
                "seconds": durations,
                "median_seconds": median,
                "examples_per_second": batch / median,
            }
        )
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
