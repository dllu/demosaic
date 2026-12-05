"""Compare two checkpoints' blind calibration on identical nonzero and zero-CA observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from fixed_qualitative import sha


def score(parent, candidate, rng):
    a, b = np.asarray(parent), np.asarray(candidate)
    delta = b - a
    index = rng.integers(len(a), size=(4000, len(a)))
    bounds = np.quantile(delta[index].mean(1), [0.025, 0.975], axis=0)
    return {
        "sources": len(a),
        "parent_mean": a.mean(0).tolist(),
        "candidate_mean": b.mean(0).tolist(),
        "paired_difference": delta.mean(0).tolist(),
        "paired_95pct": bounds.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    files, comparisons, checkpoints = {}, {}, []
    rng = np.random.default_rng(1827519)
    for panel in ("lens-estimates", "zero-ca"):
        paths = [d / (panel + ".json") for d in (args.parent, args.candidate)]
        a, b = [json.loads(f.read_text()) for f in paths]
        bindings = [x["checkpoint"]["loaded_sha256"] for x in (a, b)]
        if checkpoints and bindings != checkpoints:
            raise ValueError("The optical and zero-field panels must use the same checkpoints")
        checkpoints = bindings
        files[panel] = [sha(f) for f in paths]
        first, second = a["rows"], b["rows"]
        if [(r["source_id"], r["source_xywh"], r["seed"]) for r in first] != [
            (r["source_id"], r["source_xywh"], r["seed"]) for r in second
        ]:
            raise ValueError("Photographs or simulated acquisitions differ")
        if panel == "zero-ca":
            for k in ("false_displacement_rb", "blind_psnr", "zero_prior_psnr"):
                comparisons["zero CA " + k] = score(
                    [r[k] for r in first], [r[k] for r in second], rng
                )
            continue
        for label, selector in (
            ("all", lambda _: True),
            ("at least one color displaced by one pixel", lambda r: max(r["zero_epe"]) >= 1),
        ):
            pairs = [(u, v) for u, v in zip(first, second, strict=True) if selector(u)]
            for k in ("epe", "sigma_mae", "linear_psnr"):
                comparisons[label + " blind " + k] = score(
                    [r["modes"]["blind"][k] for r, _ in pairs],
                    [r["modes"]["blind"][k] for _, r in pairs],
                    rng,
                )
    out = dict(
        parent=args.parent.name,
        candidate=args.candidate.name,
        checkpoints=checkpoints,
        panels=files,
        metric_program_sha256=sha(Path(__file__)),
        inference="FP16 autocast, one native sensor crop per forward pass",
        interval="Individual source-paired percentile intervals, 4000 bootstrap draws",
        comparisons=comparisons,
    )
    (args.candidate / "paired-geometry.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
