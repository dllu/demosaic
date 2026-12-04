"""Measure how much evidence a dark noisy Bayer exposure carries for a missing wire patch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_spectral_wires import fixture, predict, projection
from fixed_qualitative import sha
from scipy.stats import rankdata

from demosaic.cfa import color_indices
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral


def cfa(planes, sites):
    return np.take_along_axis(planes, sites[None], axis=0)[0]


def raw_scores(received, interrupted, intact, sites, shot, read):
    """Fit the known difference after removing an unknown constant on every color phase."""
    variance = read + shot * (intact + interrupted) / 2
    pattern = intact - interrupted
    template = pattern.copy()
    for phase in np.unique(sites):
        mask = sites == phase
        template[mask] -= np.average(pattern[mask], weights=1 / variance[mask])
    weights = template / variance
    information = np.sum(weights * template)
    return [float((weights * (r - interrupted)).sum() / information) for r in received], float(
        np.sqrt(information)
    )


def summarize(rows, models):
    summary = {}
    for side in rows[0]["regions"]:
        results = [r["regions"][side] for r in rows]
        methods = {}
        for label in models:
            scores = np.array([r["scores"][label] for r in results])
            gap, intact = scores.T
            n = len(scores)
            # Mann-Whitney probability for independent draws, with half credit for ties.
            auc = (rankdata(np.r_[gap, intact])[n:].sum() - n * (n + 1) / 2) / n**2
            methods[label] = {
                "gap_mean_signed_gain": float(gap.mean()),
                "intact_mean_signed_gain": float(intact.mean()),
                "matched_pair_win_fraction": float(np.mean(intact > gap)),
                "auc": float(auc),
            }
        summary[side] = {
            "median_raw_separation_sigma": float(
                np.median([r["separation_sigma"] for r in results])
            ),
            "methods": methods,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-seed", type=int, default=897152)
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    model, _ = build_spectral(args.weights)
    quality, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    colors = color_indices("RGGB").cuda()[None]
    sites = np.tile(np.array([[0, 1], [1, 2]]), (128, 128))
    phases = np.tile(np.arange(4).reshape(2, 2), (128, 128))
    models = ("Measured CFA with known geometry", "Quality", "Spectral CA")
    wb = torch.tensor([[1.45, 1, 1.92]], device="cuda")
    matrix = torch.eye(3, device="cuda")[None]
    rows = []
    with torch.inference_mode(), ieee_fp32():
        for seed in range(args.first_seed, args.first_seed + args.count):
            inputs, continuous, full_lens, _, gap_lens = fixture(seed, matched_control=True)
            raw, _, _, bg, template, shot, read = inputs
            captures = [raw, continuous]
            observed = [x[0].cpu().numpy() for x in captures]
            gap, intact = cfa(gap_lens, sites), cfa(full_lens, sites)
            predictions = {
                label: [
                    predict(label, x, model, None, quality, colors, wb, matrix, shot, read)[0, 1]
                    .cpu()
                    .numpy()
                    for x in captures
                ]
                for label in models[1:]
            }
            row = {"seed": seed, "regions": {}}
            for side in (12, 24, 36):
                region = np.s_[128 - side // 2 : 128 + side // 2, 128 - side // 2 : 128 + side // 2]
                responses, separation = raw_scores(
                    [x[region] for x in observed],
                    gap[region],
                    intact[region],
                    phases[region],
                    shot,
                    read,
                )
                scores = {models[0]: responses}
                mask = np.zeros(sites.shape, dtype=bool)
                mask[region] = True
                for label, pair in predictions.items():
                    scores[label] = [projection(p - bg[1], template[1], mask) for p in pair]
                row["regions"][str(side)] = {"scores": scores, "separation_sigma": separation}
            rows.append(row)
    result = {
        "component_sha256": sha(args.weights),
        "quality_sha256": MODES["quality"].sha256,
        "code_sha256": sha(Path(__file__)),
        "observation_code_sha256": sha(Path(__file__).with_name("check_spectral_wires.py")),
        "protocol": "New seeds, same scene with independently noisy interrupted and continuous exposures. Matched RAW test knows the exact PSF, phase, modulation and local geometry. One constant per Bayer phase removed. Reconstructed gains use the common exact sharp wire template. AUC uses all cross-scene ranks.",
        "summary": summarize(rows, models),
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
