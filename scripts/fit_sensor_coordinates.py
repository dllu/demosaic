"""Estimate exposure-independent photometric coordinates from admitted training sensors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from naf_sensor_training import TrainingBank, draw

from demosaic.cfa import malvar
from demosaic.unified_frame import FrameUnifiedGAT
from demosaic.unified_gat import signed_gat


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=Path(".cache/unified-v10/data"))
    p.add_argument("--photos", type=Path, default=Path(".cache/unified-gat-v1/bank2"))
    a = p.parse_args()
    banks = {k: TrainingBank(a.data / k) for k in ("paired", "native")}
    banks["photo"] = TrainingBank(a.photos, "bank.json")
    rng = np.random.default_rng(810664)
    rows = []
    slots = (0, 1, 2, 6, 10, 12, 13, 17, 18)
    for j in range(180):
        i = int(rng.integers(0, 100000)) * 20 + slots[j % len(slots)]
        seed = int(rng.integers(0, 2**30))
        gen = torch.Generator(device="cuda").manual_seed(seed)
        b = draw(banks, i, 4, 256, gen, np.random.default_rng(seed))
        z = signed_gat(b["raw"], b["shot"], b["read"])
        n = FrameUnifiedGAT.noise_scale(b["shot"], b["read"])
        rgb = malvar(z, b["colors"], torch.where(b["shot"][:, None] > 0, 1.0, b["wb"]))
        lo = rgb.amin((1, 2, 3))
        width = torch.maximum(rgb.amax((1, 2, 3)) - lo, 8 * n)
        for shot, read, unit, offset, span in zip(
            b["shot"].tolist(),
            b["read"].tolist(),
            n.tolist(),
            lo.tolist(),
            width.tolist(),
            strict=True,
        ):
            rows.append(
                {
                    "shot": shot,
                    "read": read,
                    "noise": unit,
                    "offset": offset,
                    "span": span,
                    "seed": seed,
                    "domain": b["domain"],
                }
            )
    samples = np.array([[v["noise"], v["offset"], v["span"]] for v in rows])
    knots = []
    for center in (0, 0.0007, 0.002, 0.005, 0.01, 0.018, 0.03, 0.055, 0.10):
        distance = np.abs(np.log2((center + 0.0003) / (samples[:, 0] + 0.0003)))
        ids = np.argsort(distance)[: max(56, (distance < 0.32).sum())]
        black, span = np.median(samples[ids, 1:], axis=0)
        knots.append(
            {"noise": float(center), "offset": float(black), "span": float(span), "count": len(ids)}
        )
    result = {
        "program": sha(Path(__file__)),
        "banks": {k: v.index_sha for k, v in banks.items()},
        "knots": knots,
        "rows": rows,
    }
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
