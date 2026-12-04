"""Blind versus PSF-conditioned restoration on field-dependent optics and held-out radiance."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_direct_ca import measure, warp_rgb
from fixed_qualitative import sha
from prepare_ca_scenes import synthetic_canvas

from demosaic.ca_direct import load_direct
from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--weight", type=Path, default=Path("src/demosaic/weights/spectral-ca-optical.safetensors")
    )
    args = ap.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    assert sha(manifest) == cfg["manifest_sha256"]
    photos = {
        r["id"]: r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val" and min(r["shape"][:2]) >= 220
    }
    rng = np.random.default_rng(756324)
    chosen = rng.choice(sorted(photos), 64, replace=False)
    q, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    direct, dsha = load_direct(checkpoint_path("direct-ca"), "cuda")
    root = Path("src/demosaic/weights")
    parent, _ = build_spectral(root / "spectral-ca-boundary.safetensors")
    model, _ = build_spectral(args.weight)
    out = {
        "sha256": {
            k: sha(p)
            for k, p in [
                ("evaluator", Path(__file__)),
                ("simulator", Path("src/demosaic/ca_optics.py")),
                ("parent", root / "spectral-ca-boundary.safetensors"),
                ("optical", args.weight),
            ]
        },
        "manifest_sha256": sha(manifest),
        "direct_sha256": dsha,
        "quality_sha256": MODES["quality"].sha256,
        "rows": [],
    }
    with torch.inference_mode(), ieee_fp32():
        for i in range(96):
            seed = 851273 + i
            ident = str(chosen[i]) if i < len(chosen) else "procedural-" + str(seed)
            if i < len(chosen):
                source = manifest.parent / photos[ident]["cache"]
                assert sha(source) == photos[ident]["cache_sha256"]
                im = np.load(source, mmap_mode="r")
                y, x = [int(rng.integers(s - 220 + 1)) for s in im.shape[:2]]
                canvas = im[y : y + 220, x : x + 220].copy()
            else:
                x = y = 0
                canvas = synthetic_canvas(220, seed)
            meta = {}
            raw, field, c, wb, shot, read, truth = observe(
                torch.from_numpy(canvas).cuda()[None],
                torch.Generator(device="cuda").manual_seed(seed),
                size=80,
                metadata=meta,
                target_sigma_subtract=0.45,
                target_headroom=True,
                complex_lens=True,
            )
            matrix = meta["camera_inverse"].inverse()
            packed = pack(raw[:, None])
            var = packed.clamp_min(0) * shot[:, None, None, None] + read[:, None, None, None]
            for m in (q, parent, model):
                m.set_noise(shot, read)
            naive = q(packed, var, c, wb, matrix)[0].cpu()
            ys, xs = np.indices(raw.shape[-2:])
            dx, dy, bx, by = field[0].cpu().numpy()
            qgeo = warp_rgb(naive, np.array([ys + dy, xs + dx]), np.array([ys + by, xs + bx]))
            preds = {
                "Quality + geometric": qgeo,
                "Direct CA": direct(raw, field, c, wb, shot, read)[0].cpu(),
                "Boundary": parent(packed, var, c, wb, matrix, lens_offsets=field)[0].cpu(),
            }
            sigma = (meta["sensor_sigma"] ** 2 - meta["target_sigma"] ** 2).clamp_min(0).sqrt()
            for label, conditioning, mask in [
                ("Blind", None, False),
                ("Known sigma", sigma, False),
                ("Known sigma + aligned mask", sigma, True),
            ]:
                model.optical_sigma = conditioning
                model.calibrated_optics = mask
                preds[label] = model(packed, var, c, wb, matrix, lens_offsets=field)[0].cpu()
            gt = truth[0, :, 12:-12, 12:-12].cpu()
            out["rows"].append(
                {
                    "source_id": ident,
                    "xywh": [x, y, 220, 220],
                    "seed": seed,
                    "sigma_rgb": sigma[0].tolist(),
                    "noise": [shot.item(), read.item()],
                    "metrics": {
                        label: measure(im[:, 12:-12, 12:-12], gt) for label, im in preds.items()
                    },
                }
            )
    out["mean"] = {
        name: {
            k: float(np.mean([r["metrics"][name][k] for r in out["rows"]]))
            for k in out["rows"][0]["metrics"][name]
        }
        for name in out["rows"][0]["metrics"]
    }
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
