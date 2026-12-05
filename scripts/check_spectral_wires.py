"""Independent exposures of crossed wires, real gaps and smooth fields with known sharp truth."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from research_restore import candidate_mode, load_candidate
from scipy.ndimage import gaussian_filter

from demosaic.ca_direct import load_direct
from demosaic.cfa import color_indices, pack
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode


def fixture(seed, size=256, *, matched_control=False):
    rng = np.random.default_rng(seed)
    sub = 3
    y, x = (np.indices((size * sub, size * sub), dtype=np.float32) + 0.5) / sub - size / 2
    theta = rng.uniform(0, np.pi)
    pitch = rng.uniform(5.7, 13.4, 2)
    gains = np.array([0.60, 1.0, 0.78], np.float32)
    level = rng.uniform(0.0028, 0.011)
    base = (level * (1 + 0.0013 * x - 0.0006 * y))[None] * gains[:, None, None]
    channels = []
    for i, angle in enumerate((theta, theta + rng.uniform(0.65, 1.6))):
        u = (x * np.cos(angle) + y * np.sin(angle) + rng.uniform(-5, 5) + 0.00007 * x * y) / pitch[
            i
        ]
        dist = (u - np.rint(u)) * pitch[i]
        f = np.exp(-0.5 * (dist / rng.uniform(0.5, 1.1)) ** 2)
        channels.append(f[None] * gains[:, None, None] * level * rng.uniform(0.19, 0.46))
    gap = (abs(x) < 26) & (abs(y) < 24)

    def down(im):
        return im.reshape(3, size, sub, size, sub).mean((2, 4)).astype("f")

    truth = base + (channels[0] + channels[1]) * (~gap)
    smooth = down(base)
    template = down(channels[0] + channels[1])
    target = down(truth)
    lens = down(gaussian_filter(truth, (0, sub * 0.95, sub * 0.95), mode="nearest"))
    blank = down(gaussian_filter(base, (0, sub * 0.95, sub * 0.95), mode="nearest"))
    shot, read = 0.0012, 3.2e-6
    col = color_indices("RGGB")
    mask = np.tile(col.numpy().reshape(2, 2), (size // 2, size // 2))

    def capture(source):
        v = np.take_along_axis(source, mask[None], axis=0)[0]
        return torch.from_numpy(
            (rng.poisson(v / shot) * shot + rng.normal(0, read**0.5, v.shape)).astype("f")
        ).cuda()[None]

    inputs = capture(lens), capture(blank), target, smooth, template, shot, read
    if matched_control:
        unbroken = base + channels[0] + channels[1]
        continuous = down(gaussian_filter(unbroken, (0, sub * 0.95, sub * 0.95), mode="nearest"))
        return inputs, capture(continuous), continuous, blank, lens
    return inputs


def predict(which, raw, model, direct, base, colors, wb, matrix, shot, read):
    packed = pack(raw[:, None])
    if which == "Direct CA":
        return direct(
            raw,
            raw.new_zeros(1, 4, *raw.shape[-2:]),
            colors,
            wb,
            raw.new_tensor([shot]),
            raw.new_tensor([read]),
        )
    net = base if which == "Quality" else model
    net.set_noise(shot, read)
    return net(packed, shot * packed.clamp_min(0) + read, colors, wb, matrix)


def projection(image, template, mask):
    a = image[mask]
    t = template[mask]
    t = t - t.mean()
    return float((a - a.mean()) @ t / (t @ t))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--first-seed", type=int, default=518235)
    p.add_argument("--count", type=int, default=48)
    args = p.parse_args()
    model, _ = load_candidate(args.weights)
    label = "Unified GAT" if candidate_mode(args.weights) == "unified" else "Spectral CA"
    base, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    direct, _ = load_direct(checkpoint_path("direct-ca"), "cuda")
    rows = []
    with torch.inference_mode(), ieee_fp32():
        for seed in range(args.first_seed, args.first_seed + args.count):
            raw, blank, target, bg, template, shot, read = fixture(seed)
            colors = color_indices("RGGB").cuda()[None]
            wb = raw.new_tensor([[1.45, 1, 1.92]])
            matrix = torch.eye(3, device=raw.device)[None]

            y, x = np.indices(raw.shape[-2:]) - 128
            valid = (np.maximum(abs(x), abs(y)) < 104) & ((abs(x) > 38) | (abs(y) > 36))
            hole = (abs(x) < 20) & (abs(y) < 18)

            row = {"seed": seed, "metrics": {}}
            for key in ("Quality", "Direct CA", label):
                a = (
                    predict(key, raw, model, direct, base, colors, wb, matrix, shot, read)[0]
                    .cpu()
                    .numpy()
                )
                b = (
                    predict(key, blank, model, direct, base, colors, wb, matrix, shot, read)[0]
                    .cpu()
                    .numpy()
                )
                err = (a - target)[:, 16:-16, 16:-16]
                zero = (b - bg)[:, 32:-32, 32:-32]
                row["metrics"][key] = {
                    "intact_gain": projection(a[1] - bg[1], template[1], valid),
                    "absolute_gap_gain": abs(projection(a[1] - bg[1], template[1], hole)),
                    "rmse_dn16": float(np.sqrt((err**2).mean()) * 65535),
                    "smooth_rmse_dn16": float(np.sqrt((zero**2).mean()) * 65535),
                }
            rows.append(row)
    means = {
        k: {m: float(np.mean([r["metrics"][k][m] for r in rows])) for m in row["metrics"][k]}
        for k in row["metrics"]
    }
    args.output.write_text(
        json.dumps({"checkpoint_sha256": sha(args.weights), "means": means, "rows": rows}, indent=2)
        + "\n"
    )
    print(means)


if __name__ == "__main__":
    main()
