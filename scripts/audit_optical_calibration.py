"""Spatial holdout tests of Fuji center extension, decentered calibration and one-point noise priors."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import sha

from demosaic.ca_edges import refine_profile
from demosaic.calibration import estimate_noise
from demosaic.io import read_raw
from demosaic.lateral_ca import RadialCA
from demosaic.noise import Sensor
from demosaic.optical_calibration import anchored_noise, fit_decentered, registration_patches


def offsets(field, xy, shape, c):
    return np.stack(field.offset(*xy.T, shape, c), axis=1)


def split_noise(raw, meta, shot, read):
    # Nonoverlapping spatial blocks on an even CFA grid. Skip a gap between estimation and scoring.
    n = 256
    rows = np.linspace(0, raw.shape[0] - n, 10).astype(int) // 2 * 2
    cols = np.linspace(0, raw.shape[1] - n, 10).astype(int) // 2 * 2
    tiles = [[], []]
    for i, y in enumerate(rows):
        for j, x in enumerate(cols):
            tiles[(i + 3 * j) % 2].append(raw[y : y + n, x : x + n])
    estimates = [
        estimate_noise(np.concatenate(parts, axis=0), metadata=meta, max_patches=2304)
        for parts in tiles
    ]
    train, test = estimates
    new = anchored_noise(train, shot, read)
    result = {
        "nominal": [shot, read],
        "anchored": new,
        "fit": train.to_dict(),
        "test": test.to_dict(),
    }
    if test.reference_variance:
        result["holdout_prediction_over_measured"] = [
            (s * test.reference_intensity + r) / test.reference_variance
            for s, r in [(shot, read), new]
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = {"source_sha256": sha(Path(__file__)), "cases": {}}
    for key in ["3689", "3842", "5964", "3879", "2416", "02083", "L1000122"]:
        paths = [
            p
            for folder in [".cache/fixed-qualitative/sources", ".cache/real-camera-qualitative"]
            for p in Path(folder).glob("*" + key + "*")
            if p.suffix.lower() in (".raf", ".arw", ".dng")
        ]
        (path,) = paths
        raw, meta = read_raw(path)
        shot, read = Sensor(iso=meta.iso).coefficients()
        legacy = RadialCA((0, 1), (0, 0), (0, 0))
        extended = legacy
        if path.suffix.lower() == ".raf":
            try:
                legacy = RadialCA.from_raf(path)
                extended = RadialCA.from_raf(path, extend_center=True)
            except ValueError:
                pass
        rec = {
            "source_sha256": sha(path),
            "pattern": meta.pattern,
            "shape": list(raw.shape),
            "noise": split_noise(raw, meta, shot, read),
        }
        samples = registration_patches(raw, meta.pattern, extended, shot, read)
        rec["counts"] = [len(a) for a in samples]
        rec["registration"] = []
        # Original polynomial has access to the full frame. It is an in-sample comparator.
        existing, _ = refine_profile(raw, meta.pattern, legacy, shot, read)
        for fold in range(4):
            train = [[v for v in c if v[-1] != fold] for c in samples]
            fitted = fit_decentered(extended, train, raw.shape)
            for c, rows in zip((0, 2), samples):
                test = np.asarray([v for v in rows if v[-1] == fold])
                if not len(test):
                    continue
                xy = test[:, :2]
                truth = test[:, 2:4] + offsets(extended, xy, raw.shape, c)
                rec["registration"].append(
                    {
                        "fold": fold,
                        "channel": c,
                        "n": len(test),
                        "translation": fitted.translations[c // 2],
                        "median_offset_error_px": {
                            k: float(
                                np.median(
                                    np.linalg.norm(offsets(v, xy, raw.shape, c) - truth, axis=1)
                                )
                            )
                            for k, v in [
                                ("embedded", legacy),
                                ("center_extended", extended),
                                ("shipped_fullframe_fit", existing),
                                ("decentered_holdout", fitted),
                            ]
                        },
                    }
                )
        out["cases"][key] = rec
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(key, rec["counts"], rec["noise"].get("holdout_prediction_over_measured"), flush=True)


if __name__ == "__main__":
    main()
