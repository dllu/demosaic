"""Test opposite-green patch matching on held-out natural detail and known flat surfaces."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import sha
from scipy.ndimage import shift, uniform_filter


def predict(guide, values, var):
    total = np.ones_like(guide)
    out = values.copy()
    for dy in (-8, -4, 0, 4, 8):
        for dx in (-8, -4, 0, 4, 8):
            if not (dx or dy):
                continue
            d = guide - np.roll(guide, (dy, dx), axis=(0, 1))
            noise = var + np.roll(var, (dy, dx), axis=(0, 1))
            dist = uniform_filter(d * d / noise.clip(1e-12), 5)
            weight = np.exp(-1.8 * np.maximum(0, dist - 1))
            total += weight
            out += weight * np.roll(values, (dy, dx), axis=(0, 1))
    return out / total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    assert sha(manifest) == cfg["manifest_sha256"]
    val = {
        r["id"]: r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val" and min(r["shape"][:2]) >= 192
    }
    rng = np.random.default_rng(625871)
    rows = []
    for i, key in enumerate(rng.choice(sorted(val), 40, replace=False)):
        path = manifest.parent / val[key]["cache"]
        assert sha(path) == val[key]["cache_sha256"]
        im = np.load(path, mmap_mode="r")
        y, x = [int(rng.integers(s - 192 + 1)) for s in im.shape[:2]]
        g = (
            np.array(im[y : y + 192, x : x + 192, 1], dtype=float)
            / 65535
            * 2 ** rng.uniform(-2, 0.3)
        )
        g = g.clip(0, 0.97)
        flat = i % 5 == 0
        if flat:
            g[:] = rng.uniform(0.005, 0.3)
        for shot, read in [(1.6e-4, 8e-8), (0.0012, 3.2e-6)]:
            raw = rng.poisson(g / shot) * shot + rng.normal(0, np.sqrt(read), g.shape)
            a, b = raw[::2, 1::2], raw[1::2, ::2]
            truth = g[1::2, ::2]
            # Bring independent G1 to the G2 grid. The four equal taps reduce its noise variance fourfold.
            guide = shift(a, (-0.5, 0.5), order=1, mode="nearest")
            v1 = 0.25 * (shot * uniform_filter(guide, 7).clip(0) + read)
            v2 = shot * uniform_filter(b, 7).clip(0) + read
            preds = {
                "measured": b,
                "local mean": uniform_filter(b, 3),
                "same-phase patches": predict(b, b, v2),
                "cross-phase patches": predict(guide, b, v1),
            }
            cut = np.s_[12:-12, 12:-12]
            rows.append(
                {
                    "source_id": key,
                    "source_sha256": val[key]["cache_sha256"],
                    "source_xywh": [x, y, 192, 192],
                    "flat": flat,
                    "shot": shot,
                    "read": read,
                    "mse_dn16_squared": {
                        n: float(np.mean(((v[cut] - truth[cut]) * 65535) ** 2))
                        for n, v in preds.items()
                    },
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "source_sha256": sha(Path(__file__)),
                "seed": 625871,
                "manifest_sha256": sha(manifest),
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
