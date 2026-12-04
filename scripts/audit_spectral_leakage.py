"""Paired Bayer exposures for measuring texture transfer across real signal boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from demosaic.cfa import PATTERNS, color_indices, pack
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral


def observation(seed, size=256, *, coupled=False, junction=False):
    """Both noisy observations have byte-identical values outside the optical support."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size), dtype=np.float32)
    angle = rng.uniform(-0.55, 0.55)
    distance = (x - size / 2) * np.cos(angle) + (y - size / 2) * np.sin(angle)
    orientation = rng.uniform(0, np.pi)
    periods = rng.uniform(6, 14, 2)
    phase = rng.uniform(-np.pi, np.pi, 2)
    angle2 = orientation + rng.uniform(0.8, 1.6)
    amplitude = rng.uniform(0.00065, 0.0022)
    waves = []
    for theta, pitch, off in zip([orientation, angle2], periods, phase):
        waves.append(
            amplitude * np.cos(2 * np.pi * (x * np.cos(theta) + y * np.sin(theta)) / pitch + off)
        )
    modulation = waves[0] + waves[1]
    level = rng.uniform(0.005, 0.018)
    base = level * (1 + 0.0007 * (x - size / 2) - 0.0003 * (y - size / 2))
    case = ("flat", "edge", "other-texture")[seed % 3]
    if case == "edge":
        base = base + (distance >= 0) * level * 0.65
    if case == "other-texture":
        base = base + (distance >= 0) * amplitude * np.sin(2 * np.pi * (x + 0.33 * y) / 19.4)
    if junction:
        # One family of wires runs through the occlusion. Test whether that
        # independent family gives the estimator false support for the other.
        base = base + waves[1]
        modulation = waves[0]
        case = f"continuing-wire/{case}"
    gain = np.array([0.74, 1, 0.65], dtype=np.float32)
    field = modulation * (distance < 0)
    colors = color_indices(tuple(PATTERNS)[seed % 4])
    cfa = np.tile(colors.numpy().reshape(2, 2), (size // 2, size // 2))
    shot, read = 0.0012, 3.2e-6

    def sample(truth):
        optical = gaussian_filter(truth, 0.85, mode="nearest", radius=4) * gain[cfa]
        return (
            rng.poisson(optical / shot) * shot + rng.normal(0, np.sqrt(read), optical.shape)
        ).astype("f")

    same = gaussian_filter((distance < 0).astype("f"), 0.85, mode="nearest", radius=4) == 0
    if coupled:
        # Share all photons that both intensities have in common. Independent
        # Poisson increments supply only the missing intensity. Each marginal
        # still has its physical shot noise, with identical read noise in both.
        smooth = gaussian_filter(base, 0.85, mode="nearest", radius=4) * gain[cfa] / shot
        textured = gaussian_filter(base + field, 0.85, mode="nearest", radius=4) * gain[cfa] / shot
        common = np.minimum(smooth, textured)
        shared = rng.poisson(common) * shot + rng.normal(0, np.sqrt(read), smooth.shape)
        control = (shared + rng.poisson(smooth - common) * shot).astype("f")
        active = (shared + rng.poisson(textured - common) * shot).astype("f")
    else:
        control = sample(base)
        active = sample(base + field)
        active[same] = control[same]
    assert np.array_equal(active[distance >= 6], control[distance >= 6])
    return control, active, base.astype("f"), field, modulation, distance, colors, shot, read, case


def run_model(model, images, colors, shot, read):
    x = pack(torch.as_tensor(np.stack(images), device="cuda")[:, None])
    c = colors.cuda()[None].expand(len(x), -1)
    model.set_noise(shot, read)
    return (
        model(
            x,
            x.clamp_min(0) * shot + read,
            c,
            x.new_tensor([[1.6, 1, 1.85]]).expand(len(x), -1),
            torch.eye(3, device=x.device)[None].expand(len(x), -1, -1),
        )[:, 1]
        .cpu()
        .numpy()
    )


def scores(pair, data):
    _, _, base, field, carrier, distance, *_ = data
    delta = pair[1] - pair[0]
    error = pair[1] - base - field
    interior = np.zeros_like(distance, dtype=bool)
    interior[16:-16, 16:-16] = True
    result = {}
    # A high-pass filter centered just outside the seam can see true signal
    # inside it. Normalize using only the byte-identical exterior photosites
    # for the boundary-specific measure.
    exterior = (distance >= 6).astype("f")
    weights = gaussian_filter(exterior, 3)
    outside_detail = delta - gaussian_filter(delta * exterior, 3) / np.maximum(weights, 1e-8)
    for name, span in {
        "intact": (-96, -18),
        "outside-6-12": (6, 12),
        "outside-12-24": (12, 24),
        "outside-24-48": (24, 48),
        "outside-48-96": (48, 96),
    }.items():
        mask = interior & (distance >= span[0]) & (distance < span[1])
        t = carrier[mask].astype("d")
        t -= t.mean()
        d = delta[mask].astype("d")
        # Strip gradual brightness errors before quantifying false fine texture.
        detail = (delta - gaussian_filter(delta, 3))[mask]
        result[name] = {
            "signed_transfer": float(t @ d / (t @ t)),
            "counterfactual_rms_dn16": float(np.sqrt(np.mean(d**2)) * 65535),
            "counterfactual_highpass_dn16": float(np.sqrt(np.mean(detail**2)) * 65535),
            "error_rms_dn16": float(np.sqrt(np.mean(error[mask] ** 2)) * 65535),
        }
        if name.startswith("outside"):
            result[name]["exterior_highpass_dn16"] = float(
                np.sqrt(np.mean(outside_detail[mask] ** 2)) * 65535
            )
    flat = interior & (distance > 12)
    residual = pair[0] - base
    result["blank"] = {
        "residual_highpass_dn16": float(
            np.sqrt(np.mean((residual - gaussian_filter(residual, 3))[flat] ** 2)) * 65535
        ),
        "rmse_dn16": float(np.sqrt(np.mean(residual[flat] ** 2)) * 65535),
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--seed", type=int, default=452190)
    p.add_argument(
        "--coupled",
        action="store_true",
        help="Share read noise and common Poisson photons throughout the field",
    )
    p.add_argument(
        "--junction",
        action="store_true",
        help="One independent wire family continues past the boundary",
    )
    args = p.parse_args()
    base, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    models = {"Quality": base, **{f.stem: build_spectral(f)[0] for f in args.models}}
    rows = []
    tiles = []
    with torch.inference_mode(), ieee_fp32():
        for seed in range(args.seed, args.seed + args.count):
            data = observation(seed, coupled=args.coupled, junction=args.junction)
            control, active, truth, field, _, _, colors, shot, read, kind = data
            vals = {
                k: run_model(m, [control, active], colors, shot, read) for k, m in models.items()
            }
            rows.append(
                {
                    "seed": seed,
                    "case": kind,
                    "methods": {k: scores(a, data) for k, a in vals.items()},
                }
            )
            if len(rows) <= 3:
                region = np.s_[72:184, 78:190]
                examples = {
                    "Noisy CFA": active,
                    "Exact green": truth + field,
                    **{k: a[1] for k, a in vals.items()},
                }
                tiles.append(
                    (
                        kind,
                        [
                            (
                                k,
                                np.uint8(
                                    255
                                    * np.clip(
                                        1.055 * (np.maximum(a[region], 0) * 16) ** (1 / 2.4)
                                        - 0.055,
                                        0,
                                        1,
                                    )
                                ),
                            )
                            for k, a in examples.items()
                        ],
                    )
                )
    summary = {}
    for name in models:
        summary[name] = {}
        for zone in rows[0]["methods"][name]:
            summary[name][zone] = {}
            for metric in rows[0]["methods"][name][zone]:
                a = np.array([r["methods"][name][zone][metric] for r in rows])
                summary[name][zone][metric] = {
                    "mean": float(a.mean()),
                    "p95_abs": float(np.quantile(abs(a), 0.95)),
                }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "code_sha256": sha(Path(__file__)),
                "sources": {k.stem: sha(k) for k in args.models},
                "quality_sha256": MODES["quality"].sha256,
                "noise": [0.0012, 3.2e-6],
                "display_ev": 4,
                "coupled_photons": args.coupled,
                "continuing_cross_wire": args.junction,
                "board_roi": [78, 72, 112, 112],
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    board = Image.new("RGB", (max(len(v) for _, v in tiles) * 168, len(tiles) * 145), "white")
    draw = ImageDraw.Draw(board)
    for i, (kind, items) in enumerate(tiles):
        for j, (name, arr) in enumerate(items):
            draw.text((j * 168, i * 145), kind, fill="black")
            draw.text((j * 168, i * 145 + 12), name.replace("spectral-ca-", ""), fill="black")
            board.paste(Image.fromarray(arr), (j * 168, i * 145 + 26))
    board.save(args.output.with_suffix(".png"))
    print(
        {
            k: {
                r: round(x["counterfactual_highpass_dn16"]["mean"], 2)
                for r, x in v.items()
                if r.startswith("outside")
            }
            for k, v in summary.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
