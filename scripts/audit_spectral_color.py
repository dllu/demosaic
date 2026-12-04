"""Measure transfer of a one-color optical pattern into physically unchanged color planes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from scipy.ndimage import gaussian_filter

from demosaic.cfa import PATTERNS, color_indices, pack
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral


def chromatic_observation(seed, channel, size=256):
    rng = np.random.default_rng(seed)
    y, x = np.indices((2 * size, 2 * size), dtype="f") / 2 + 0.25
    angle = rng.uniform(0, np.pi)
    pitch = rng.uniform(6.5, 13.8)
    wave = np.cos(
        2 * np.pi * (x * np.cos(angle) + y * np.sin(angle)) / pitch + rng.uniform(-np.pi, np.pi)
    )
    level = rng.uniform(0.005, 0.028)
    scale = level * rng.uniform(0.12, 0.38)
    background = np.asarray(rng.uniform(0.6, 1.4, 3) * level, dtype="f")
    target = (wave * scale).reshape(size, 2, size, 2).mean((1, 3))
    detector = (
        gaussian_filter(wave * scale, 1.5, radius=6, mode="nearest")
        .reshape(size, 2, size, 2)
        .mean((1, 3))
    )
    colors = color_indices(tuple(PATTERNS)[seed % 4])
    cfa = np.tile(colors.numpy().reshape(2, 2), (size // 2, size // 2))
    low = background[cfa]
    high = low + detector * (cfa == channel)
    shot, read = (0.0012, 3.2e-6) if seed % 2 else (0.00016, 8e-8)
    common = np.minimum(low, high)
    shared = rng.poisson(common / shot) * shot + rng.normal(0, read**0.5, common.shape)
    control = (shared + rng.poisson((low - common) / shot) * shot).astype("f")
    active = (shared + rng.poisson((high - common) / shot) * shot).astype("f")
    if not np.array_equal(control[cfa != channel], active[cfa != channel]):
        raise ValueError("Unchanged color sites differ")
    return np.stack([control, active]), colors, shot, read, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    q, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    models = {"Quality": q, **{p.stem: build_spectral(p)[0] for p in args.weights}}
    rows = []
    wb = torch.tensor([[1.6, 1, 1.7]], device="cuda").expand(2, -1)
    mat = torch.eye(3, device="cuda")[None].expand(2, -1, -1)
    with torch.inference_mode(), ieee_fp32():
        for i in range(args.count):
            channel = i % 3
            seed = 923881 + i
            raw, c, shot, read, target = chromatic_observation(seed, channel)
            packed = pack(torch.from_numpy(raw).cuda()[:, None])
            scores = {}
            t = target[24:-24, 24:-24].astype("d")
            t -= t.mean()
            for name, model in models.items():
                model.set_noise(shot, read)
                y = model(
                    packed, packed.clamp_min(0) * shot + read, c.cuda()[None].expand(2, -1), wb, mat
                )
                d = (y[1] - y[0])[:, 24:-24, 24:-24].cpu().numpy()
                scores[name] = (np.sum(d * t[None], axis=(1, 2)) / np.sum(t * t)).tolist()
            rows.append(
                {
                    "channel": channel,
                    "seed": seed,
                    "shot": shot,
                    "read": read,
                    "raw_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                    "transfer": scores,
                }
            )
    summary = {}
    for name in models:
        summary[name] = {}
        for i, ch in enumerate("RGB"):
            a = np.array([r["transfer"][name] for r in rows if r["channel"] == i])
            sample = np.random.default_rng(173890 + i).choice(len(a), (5000, len(a)))
            summary[name][ch] = {
                "mean": a.mean(0).tolist(),
                "p95_absolute": np.quantile(abs(a), 0.95, axis=0).tolist(),
                "95pct_mean": np.percentile(a[sample].mean(1), [2.5, 97.5], axis=0).T.tolist(),
            }
    args.output.write_text(
        json.dumps(
            {
                "sources": {p.stem: sha(p) for p in args.weights},
                "quality_sha256": MODES["quality"].sha256,
                "evaluator": sha(Path(__file__)),
                "basis": "linear camera RGB; columns are the three output channels",
                "sensor_roi": [24, 24, 208, 208],
                "precision": "CUDA IEEE FP32",
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
