"""Measure spatial noise in a lens-capped ISO sweep and test shot dominance on lit RAWs."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from demosaic.calibration import estimate_noise
from demosaic.experiments.artifacts import reference
from demosaic.io import read_raw
from demosaic.safety import writable_path


def tiles(raw, side=512):
    h, w = raw.shape
    for y in np.linspace(0, (h - side) // 2, 5, dtype=int) * 2:
        for x in np.linspace(0, (w - side) // 2, 5, dtype=int) * 2:
            yield int(x), int(y), raw[y : y + side, x : x + side]


def plane_stats(a, black, white):
    # Native same-phase adjacent pairs. At lag two sensor pixels, half the
    # difference variance estimates independent noise plus uncorrelated fixed pattern.
    dy = (a[1::2] - a[::2]).ravel()
    dx = (a[:, 1::2] - a[:, ::2]).ravel()
    dxvar, dyvar = [float(np.var(v, dtype=np.float64) / 2) for v in (dx, dy)]
    delta = np.concatenate((dx, dy))
    q = np.quantile(delta, [0.001, 0.25, 0.75, 0.999])
    iqr_sd = (q[2] - q[1]) / (1.3489795 * np.sqrt(2))
    center = float(np.median(a))
    return {
        "median": center,
        "adjacent_spatial_variance": (dxvar + dyvar) / 2,
        "horizontal_variance": dxvar,
        "vertical_variance": dyvar,
        "iqr_adjacent_sd": float(iqr_sd),
        "trimmed_adjacent_variance": float(
            np.var(delta[(delta >= q[0]) & (delta <= q[3])], dtype=np.float64) / 2
        ),
        "above_8sigma_fraction": float((a > center + max(8 * iqr_sd, 2 / (white - black))).mean()),
        "adc_floor_fraction": float((a <= (-black + 0.5) / (white - black)).mean()),
        "negative_fraction": float((a < 0).mean()),
    }


def block_levels(crop):
    h, w = crop.shape
    groups = crop[: h // 16 * 16, : w // 16 * 16].reshape(h // 16, 8, 2, w // 16, 8, 2)
    # One saturated ADC measurement censors its phase block.
    levels = groups.mean(axis=(1, 4)).clip(min=0)
    valid = groups.max(axis=(1, 4)) < 0.99
    return np.where(valid, levels, np.nan).transpose(0, 2, 1, 3).reshape(-1, 4)


def dominance(levels, shot, floor):
    threshold = np.asarray(floor) / shot
    valid = np.isfinite(levels)
    if not valid.any():
        return None
    return {
        "crossover": threshold.tolist(),
        "fraction_shot_over_half": float((levels > threshold)[valid].mean()),
        "fraction_shot_over_90pct": float((levels > 9 * threshold)[valid].mean()),
        "median_shot_fraction": float(
            np.nanmedian(shot * levels / (shot * levels + floor + 1e-20))
        ),
    }


def analyze(args):
    out = writable_path(args.output)
    if out.suffix != ".json" or out in {p.resolve() for p in [*args.dark, *args.light]}:
        raise ValueError("Choose a JSON result path distinct from the RAW inputs")
    out.parent.mkdir(exist_ok=True, parents=True)
    meta_fields = [
        "Model",
        "ISO",
        "ExposureTime",
        "BitsPerSample",
        "BlackLevel",
        "LongExposureNoiseReduction",
    ]
    rows = json.loads(
        subprocess.check_output(
            [
                "exiftool",
                "-j",
                "-n",
                *["-" + k for k in meta_fields],
                *map(str, [*args.dark, *args.light]),
            ]
        )
    )
    exifs = {Path(r["SourceFile"]).resolve(): {k: r.get(k) for k in meta_fields} for r in rows}
    darks = []
    for path in sorted(args.dark):
        raw, meta = read_raw(path)
        phase = []
        for i in range(4):
            stats = [
                plane_stats(
                    tile[i // 2 :: 2, i % 2 :: 2], meta.black_levels[i], meta.white_levels[i]
                )
                for _, _, tile in tiles(raw)
            ]
            phase.append({k: float(np.median([s[k] for s in stats])) for k in stats[0]})
        darks.append(
            {
                "file": path.name,
                "sha256": reference(path)["sha256"],
                "exif": exifs[path.resolve()],
                "model": meta.camera,
                "iso": int(meta.iso),
                "pattern": meta.pattern,
                "black": meta.black_levels,
                "white": meta.white_levels,
                "geometry": raw.shape,
                "phases": phase,
            }
        )
        print(path.name, meta.iso, flush=True)
    profile_file = Path("docs/results/scene-detail-v2/gfx.json")
    policy_rows = json.loads(profile_file.read_text())["rows"]
    profiles = {
        k: next(r for r in policy_rows if r["id"] == "mesh-" + k + "-fine-green-mesh-left")
        for k in ("nominal", "profile3879")
    }
    scenes = []
    for path in args.light:
        raw, meta = read_raw(path)
        fit = estimate_noise(raw, metadata=meta).to_dict()
        levels = np.concatenate([block_levels(crop) for _, _, crop in tiles(raw)])
        row = {
            "file": path.name,
            "sha256": reference(path)["sha256"],
            "model": meta.camera,
            "iso": meta.iso,
            "pattern": meta.pattern,
            "fit": fit,
            "exif": exifs[path.resolve()],
            "black": meta.black_levels,
            "white": meta.white_levels,
            "sampled_phase_blocks": levels.size,
            "unclipped_phase_blocks": int(np.isfinite(levels).sum()),
            "signal_p10_median_p90": np.nanquantile(levels, [0.1, 0.5, 0.9]).tolist(),
        }
        if fit["reliable"]:
            row["lit_fit"] = dominance(levels, fit["shot"], fit["read"])
            matched = [
                r
                for r in darks
                if r["model"] == meta.camera
                and r["iso"] == meta.iso
                and r["pattern"] == meta.pattern
                and r["exif"]["BitsPerSample"] is not None
                and r["exif"]["BitsPerSample"] == row["exif"]["BitsPerSample"]
            ]
            if matched:
                floor = np.median(
                    [[v["adjacent_spatial_variance"] for v in r["phases"]] for r in matched], axis=0
                )
                row["same_iso_long_dark"] = dominance(levels, fit["shot"], floor)
                row["shot_slope_sensitivity"] = [
                    dominance(levels, a, floor) for a in fit["shot_interval"]
                ]
                row["dark_file_sha256"] = [r["sha256"] for r in matched]
        if (
            meta.camera.endswith("GFX100S")
            and meta.iso == 6400
            and ("DSCF3879" in path.name or "DSCF3842" in path.name)
        ):
            row["standing_profiles"] = {
                k: dominance(levels, r["shot"], r["read"]) for k, r in profiles.items()
            }
            row["standing_profile_source"] = reference(profile_file)
            row["native_regions"] = {}
            for r in policy_rows:
                x, y, w, h = r["roi"]
                if r["source"]["sha256"] == row["sha256"] and r["id"].startswith(
                    ("main-", "mesh-nominal-")
                ):
                    local = block_levels(raw[y : y + h, x : x + w])
                    row["native_regions"][r["id"]] = {
                        k: dominance(local, pr["shot"], pr["read"]) for k, pr in profiles.items()
                    }
        scenes.append(row)
        print(path.name, fit["reliable"], fit.get("shot"), flush=True)
    result = {
        "method": "25 equally spaced native 512px tiles; each reported dark value is the median over the 25 per-phase estimates. Half the variance of same-phase differences at two sensor pixels. Long-exposure spatial proxy includes read, thermal, ADC and fixed-pattern differences; correlated components may cancel. IQR and trimmed values are robust diagnostics. A phase block containing any measurement at or above 0.99 is omitted. Lit signals average 8x8 samples of the same phase in 16x16 blocks. Fractions count these phase blocks, not photos or independent frames.",
        "roi_origins": [[x, y] for x, y, _ in tiles(np.broadcast_to(0, darks[0]["geometry"]))],
        "dark": darks,
        "lit": scenes,
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--dark", nargs="+", type=Path, required=True)
    p.add_argument("--light", nargs="*", type=Path, default=[])
    analyze(p.parse_args())
