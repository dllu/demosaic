"""Measure highlight color and exposure response on held-out, native-resolution linear QI crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.color import render
from demosaic.data import camera_pair
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    config = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(config["manifest"])
    if sha(manifest) != config["manifest_sha256"]:
        raise ValueError("QI corpus differs from the evaluation manifest")
    heldout = {
        row["id"]: row
        for row in map(json.loads, manifest.read_text().splitlines())
        if row["split"] == "val" and min(row["shape"][:2]) >= 128
    }
    optical = json.loads(Path("docs/results/direct-ca-v1/optical.json").read_text())
    used = {row["source_id"] for row in (*optical["rows"], *optical["fresh_rows"])}
    seed = 906875
    rng = np.random.default_rng(seed)
    sources = rng.choice(sorted(set(heldout) - used), 96, replace=False)
    quality, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    models = {"Quality": quality}
    identities = {"Quality": MODES["quality"].sha256}
    for path in args.checkpoints:
        models[path.stem] = build_spectral(path)[0]
        identities[path.stem] = sha(path)
    rows = []
    size = 128
    with torch.inference_mode(), ieee_fp32():
        for i, ident in enumerate(sources):
            item = heldout[ident]
            file = manifest.parent / item["cache"]
            if sha(file) != item["cache_sha256"]:
                raise ValueError(f"Held-out source hash mismatch: {ident}")
            array = np.load(file, mmap_mode="r")
            y, x = [int(rng.integers(0, n - size + 1)) for n in array.shape[:2]]
            crop = np.array(array[y : y + size, x : x + size], dtype=np.int32)
            rgb = torch.from_numpy(crop).cuda().permute(2, 0, 1)[None].float() / 65535
            camera = torch.as_tensor(
                rng.uniform(0, 0.16, (1, 3, 3)), device="cuda", dtype=rgb.dtype
            )
            camera = camera + torch.diag_embed(1 - camera.sum(2))
            matrix = camera.inverse()
            wb = rgb.new_tensor([rng.uniform(1.1, 2.8), 1, rng.uniform(1.1, 2.7)])[None]
            pattern = tuple(PATTERNS)[i % len(PATTERNS)]
            colors = color_indices(pattern, device="cuda")[None]
            # Share the camera and noise family between the three exposures of each source.
            shot, read = ((0.0, 0.0), (1.0e-5, 2.0e-9), (1.6e-4, 8.0e-8))[(i // 4) % 3]
            for net in models.values():
                net.set_noise(shot, read)
            for j, factor in enumerate((1.0, 2.5, 6.0)):
                clean, reference = camera_pair(
                    rgb * factor, camera, wb, reconstruct_highlights=True
                )
                sites = mosaic(clean, colors)
                generator = torch.Generator(device="cuda").manual_seed(seed + 3 * i + j)
                if shot:
                    sites = torch.poisson(sites.clamp_min(0) / shot, generator=generator) * shot
                    sites += (
                        torch.randn(sites.shape, device="cuda", generator=generator) * read**0.5
                    )
                raw = (sites.clamp(0, 1) * 65535).round() / 65535
                truth = render(reference, wb, matrix)[:, :, 8:-8, 8:-8]
                colored_highlight = (truth.amax(dim=1) >= 0.95) & (truth.amin(dim=1) < 0.9)
                highlight_pixels = int(colored_highlight.sum())
                row = {
                    "id": str(ident),
                    "file_sha256": item["cache_sha256"],
                    "xywh": [x, y, size, size],
                    "exposure": factor,
                    "pattern": pattern,
                    "shot": shot,
                    "read": read,
                    "colored_highlight_pixels": highlight_pixels,
                    "clipped_fraction": (raw >= 1).float().mean().item(),
                    "metrics": {},
                }
                for label, model in models.items():
                    pred = model(raw, shot * raw + read, colors, wb, matrix)
                    diff = render(pred, wb, matrix)[:, :, 8:-8, 8:-8] - truth
                    row["metrics"][label] = {
                        "srgb_psnr_db": (
                            -10 * diff.square().mean().clamp_min(1e-12).log10()
                        ).item(),
                        "colored_highlight_mae": (
                            diff.abs().mean(dim=1)[colored_highlight].mean().item()
                            if highlight_pixels
                            else None
                        ),
                        "chroma_mae": (diff - diff.mean(dim=1, keepdim=True)).abs().mean().item(),
                    }
                rows.append(row)
    result = {
        "manifest_sha256": sha(manifest),
        "excluded_optical_sha256": sha(Path("docs/results/direct-ca-v1/optical.json")),
        "seed": seed,
        "implementation_sha256": sha(Path(__file__)),
        "checkpoint_sha256": identities,
        "precision": "CUDA IEEE FP32",
        "means": {},
        "rows": rows,
    }
    for exposure in (1.0, 2.5, 6.0):
        selection = [row for row in rows if row["exposure"] == exposure]
        result["means"][exposure] = {
            label: {
                key: float(np.mean([r["metrics"][label][key] for r in selection]))
                for key in ("srgb_psnr_db", "chroma_mae")
            }
            for label in models
        }
        pixels = sum(r["colored_highlight_pixels"] for r in selection)
        if pixels:
            for label in models:
                result["means"][exposure][label]["colored_highlight_mae"] = (
                    sum(
                        r["metrics"][label]["colored_highlight_mae"] * r["colored_highlight_pixels"]
                        for r in selection
                        if r["colored_highlight_pixels"]
                    )
                    / pixels
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["means"], flush=True)


if __name__ == "__main__":
    main()
