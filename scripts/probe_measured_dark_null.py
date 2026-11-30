"""Evaluate a scalar long-dark floor on spatially withheld native dark-field regions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from analyze_dark_sweep import tiles

from demosaic.cfa import color_indices, pack
from demosaic.experiments.artifacts import reference
from demosaic.inference import load_checkpoint
from demosaic.io import read_raw
from demosaic.precision import ieee_fp32
from demosaic.safety import writable_path


def run(args):
    output = writable_path(args.output)
    if output.suffix != ".json" or output == args.sweep.resolve():
        raise ValueError("Choose a JSON result path distinct from the noise sweep")
    sweep = json.loads(args.sweep.read_text())
    model, state = load_checkpoint(args.checkpoint, "cuda")
    checkpoint = state["loaded_sha256"]
    del state
    model.eval().to(memory_format=torch.channels_last)
    records = []
    for r in sweep["dark"]:
        path = args.directory / r["file"]
        if reference(path)["sha256"] != r["sha256"]:
            raise ValueError("Dark bytes differ from the spatial diagnostic")
        raw, meta = read_raw(path)
        h, w = raw.shape
        origins = [
            (2 * int(w * col / 2), 2 * int(h * row / 2))
            for col, row in ((0.10, 0.12), (0.36, 0.37), (0.62, 0.63), (0.85, 0.86))
        ]
        for x, y in origins:
            if any(
                x < a + 512 and a < x + 512 and y < b + 512 and b < y + 512
                for a, b, _ in tiles(raw)
            ):
                raise ValueError("Dark evaluation window overlaps its noise estimation windows")
        native = torch.from_numpy(
            np.stack([raw[y : y + 512, x : x + 512] for x, y in origins])
        ).cuda()
        obs = pack(native[:, None])
        n = len(origins)
        colors = color_indices(meta.pattern, device="cuda")[None].expand(n, -1)
        wb = torch.tensor(meta.white_balance, device="cuda", dtype=torch.float32)[None].expand(
            n, -1
        )
        mat = torch.tensor(meta.camera_to_srgb, device="cuda", dtype=torch.float32)[None].expand(
            n, -1, -1
        )
        shot = 2e-5 * r["iso"] / 100
        nominal = 1.6e-9 * (r["iso"] / 100) ** 2
        empirical = np.mean([p["adjacent_spatial_variance"] for p in r["phases"]])
        policies = {}
        for name, floor in (("nominal", nominal), ("spatial_dark", float(empirical))):
            model.set_noise(shot, floor)
            pred = model(obs, obs.clamp_min(0) * shot + floor, colors, wb, mat)
            # Drop border context equally. Report signal around black and spatial
            # variation separately so suppressing bias is distinguishable from smoothing.
            value = pred[..., 64:-64, 64:-64].float() * 65535
            policies[name] = {
                "read_variance": floor,
                "mean_rgb_dn16": value.mean(dim=(0, 2, 3)).tolist(),
                "rms_about_black_dn16": float(value.square().mean().sqrt()),
                "centered_spatial_rms_dn16": float(
                    value.var(dim=(2, 3), correction=0).mean().sqrt()
                ),
            }
        records.append(
            {
                "iso": r["iso"],
                "sha256": r["sha256"],
                "source_roi_origins": origins,
                "tile": 512,
                "border": 64,
                "shot": shot,
                "policies": policies,
            }
        )
    output.write_text(
        json.dumps(
            {
                "checkpoint_sha256": checkpoint,
                "sweep": reference(args.sweep),
                "policy": "Corpus EMA CUDA IEEE FP32; four 512 native patches, central 384 scored, no incident light. Same nominal ISO-scaled shot slope in both arms. Different spatial windows in the same frame; no independent temporal repeat or detail target.",
                "rows": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "sweep", "directory", "output"):
        p.add_argument(name, type=Path)
    with torch.inference_mode(), ieee_fp32():
        run(p.parse_args())
