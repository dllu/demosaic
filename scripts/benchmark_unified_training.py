"""Measure forward/backward/AdamW throughput of the large signed-GAT network."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from demosaic.unified_gat import UnifiedGAT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.manual_seed(3812)
    torch.set_num_threads(2)
    model = UnifiedGAT().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    rows = []
    for size, batch in ((96, 4), (128, 4), (96, 8)):
        raw = torch.rand(batch, 4, size // 2, size // 2, device="cuda")
        c = torch.tensor([0, 1, 1, 2], device="cuda").expand(batch, -1)
        model.set_noise(0.00045, 4e-7)
        results = []
        for i in range(9):
            torch.cuda.synchronize()
            t = time.monotonic()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(raw, None, c, return_gat=True)
            out.square().mean().backward()
            opt.step()
            torch.cuda.synchronize()
            if i >= 3:
                results.append(time.monotonic() - t)
        rows.append(
            dict(
                size=size,
                batch=batch,
                seconds=results,
                examples_per_second=batch / statistics.median(results),
            )
        )
    result = dict(
        gpu=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in model.parameters()),
        precision="BF16 hidden, FP32 signed GAT, input skip and output",
        rows=rows,
    )
    args.output.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
