"""Search for coherent false texture on known, finely sampled uniform or sloping surfaces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from PIL import Image, ImageDraw
from research_restore import candidate_mode
from scipy.ndimage import gaussian_filter

from demosaic.cfa import PATTERNS, color_indices, mosaic, unpack
from demosaic.inference import restore_tiled
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode


def residual_metrics(prediction, truth):
    # Remove the known color, slope and residual broad shading before measuring oscillations.
    residual = (prediction - truth)[:, 16:-16, 16:-16]
    hp = residual - gaussian_filter(residual, (0, 4, 4))
    h, w = hp.shape[-2:]
    window = np.hanning(h)[:, None] * np.hanning(w)
    spectrum = 2 * abs(np.fft.rfft2(hp * window)) / window.sum()
    freq = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    band = (freq >= 0.06) & (freq < 0.30)
    return {
        "green_highpass_rms_dn16": float(np.mean(hp[1] ** 2) ** 0.5 * 65535),
        "chroma_highpass_rms_dn16": float(np.mean((hp[[0, 2]] - hp[1:2]) ** 2) ** 0.5 * 65535),
        "largest_green_sinusoid_dn16": float(spectrum[1, band].max() * 65535),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument(
        "--export-policy",
        action="store_true",
        help="Use normal tiled restoration including RAW smooth-region reconciliation",
    )
    args = parser.parse_args()
    models = {"Quality": load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)}
    models.update({p.stem: load_mode(candidate_mode(p), p, sha(p)) for p in args.weights})
    size = 256
    y, x = np.indices((size, size), dtype="f") / size - 0.5
    rows = []
    examples = []
    profiles = [(0.00016, 8e-8), (0.0012, 3.2e-6), (0.0035, 1.9e-5)]
    with torch.inference_mode(), ieee_fp32():
        for i in range(args.count):
            seed = 1490719 + i
            rng = np.random.default_rng(seed)
            shot, read = profiles[i % 3]
            level = 2 ** rng.uniform(-9, -2)
            flat = i % 2 == 0
            slope = (
                np.ones_like(x)
                if flat
                else 1 + x * rng.uniform(-0.56, 0.56) + y * rng.uniform(-0.56, 0.56)
            )
            truth = (level * rng.uniform(0.55, 1.55, (3, 1, 1)) * slope).astype("f")
            c = color_indices(tuple(PATTERNS)[i % 4], device="cuda")[None]
            gt = torch.from_numpy(truth).cuda()[None]
            sig = mosaic(gt, c).expand(2, -1, -1, -1)
            g = torch.Generator(device="cuda").manual_seed(seed)
            raw = (
                torch.poisson(sig / shot, generator=g) * shot
                + torch.randn(sig.shape, device="cuda", generator=g) * read**0.5
            )
            wb = raw.new_tensor([[1.6, 1, 1.7]]).expand(2, -1)
            matrix = torch.eye(3, device="cuda")[None].expand(2, -1, -1)
            row = {
                "seed": seed,
                "flat": flat,
                "level": level,
                "shot": shot,
                "read": read,
                "raw_sha256": hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),
                "models": {},
            }
            panels = []
            for k, (model, _, policy) in models.items():
                model.set_noise(shot, read)
                if args.export_policy:
                    out = []
                    for exposure in unpack(raw)[:, 0].cpu():
                        restored, _ = restore_tiled(
                            model,
                            exposure,
                            c[0].cpu(),
                            shot=shot,
                            read=read,
                            wb=wb[0].cpu(),
                            matrix=matrix[0].cpu(),
                            **policy,
                        )
                        out.append(restored.numpy())
                else:
                    out = (
                        model(raw, raw.clamp_min(0) * shot + read, c.expand(2, -1), wb, matrix)
                        .cpu()
                        .numpy()
                    )
                repeat = [residual_metrics(im, truth) for im in out]
                row["models"][k] = {
                    field: float(np.mean([u[field] for u in repeat])) for field in repeat[0]
                }
                if i < 3:
                    err = out[0][1] - truth[1]
                    hp = (err - gaussian_filter(err, 4)) * 65535
                    panels.append((k, np.uint8(np.clip(128 + hp[72:184, 72:184] * 3, 0, 255))))
            if panels:
                examples.append((i, panels))
            rows.append(row)
    summary = {}
    for k in models:
        summary[k] = {}
        for name, select in (
            ("all", rows),
            ("uniform", [r for r in rows if r["flat"]]),
            ("slope", [r for r in rows if not r["flat"]]),
        ):
            summary[k][name] = {}
            for metric in select[0]["models"][k]:
                values = np.array([r["models"][k][metric] for r in select])
                summary[k][name][metric] = {
                    "mean": values.mean(),
                    "p95": np.quantile(values, 0.95),
                    "max": values.max(),
                }
    args.output.write_text(
        json.dumps(
            {
                "source_sha256": sha(Path(__file__)),
                "checkpoints": {
                    "Quality": MODES["quality"].sha256,
                    **{p.stem: sha(p) for p in args.weights},
                },
                "count": len(rows),
                "draws_per_surface": 2,
                "single_exposure_metric": "average of two independent scores per surface",
                "precision": "Public tiled export" if args.export_policy else "CUDA IEEE FP32",
                **(
                    {"export_policies": {k: v[2] for k, v in models.items()}}
                    if args.export_policy
                    else {}
                ),
                "residual_board": "native 112x112 green residual at (72,72); gray=128, 3 display codes per DN16",
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    board = Image.new("RGB", (148 * len(models), 144 * len(examples)), "white")
    pen = ImageDraw.Draw(board)
    for i, panels in examples:
        for j, (name, pixels) in enumerate(panels):
            pen.text((j * 148, i * 144), name.removeprefix("spectral-ca-"), fill="black")
            pen.text((j * 148, i * 144 + 13), f"surface {i + 1}", fill="black")
            board.paste(Image.fromarray(pixels), (j * 148, i * 144 + 28))
    board.save(args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
