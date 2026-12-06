"""Separate the fixed 427-photo ADC observation from the six noisy conditions by source."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import sha
from report_spectral_quality import compare_scores

root = Path("docs/results")
source = root / "unified-repeat-targets"
baseline_name = "fusion-origin-16000"


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["stage"] == "photo":
                yield row


def source_means(name):
    receipt = json.loads((root / name / "primary.json").read_bytes())
    path = root / name / "primary-rows.jsonl.gz"
    assert sha(path) == receipt["observations_sha256"]
    result = defaultdict(lambda: defaultdict(dict))
    for row in rows(path):
        phases = result[row["id"]][row["condition"]]
        assert row["pattern"] not in phases
        phases[row["pattern"]] = row["metrics"]["srgb_psnr"]
    assert len(result) == 427 and all(len(v) == 7 for v in result.values())
    assert all(len(phases) == 4 for v in result.values() for phases in v.values())
    return {
        s: {condition: float(np.mean(list(phases.values()))) for condition, phases in v.items()}
        for s, v in result.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoints", nargs="+")
    args = parser.parse_args()
    ref_rows = source / "primary-attribution-rows.json.gz"
    ref_meta = json.loads((source / "primary-attribution.json").read_bytes())
    assert sha(ref_rows) == ref_meta["observations"]
    known_deltas = json.load(gzip.open(ref_rows, "rt"))["scores"][baseline_name]
    fusion = source_means(baseline_name)
    quality = {
        s: {c: value - known_deltas[s][c] for c, value in v.items()} for s, v in fusion.items()
    }
    original = root / "full-corpus-long100k-primary-v1/primary.json"
    assert sha(original) == ref_meta["quality_primary"]
    q = json.loads(original.read_bytes())
    for s, conditions in quality.items():
        assert (
            abs(
                np.mean(list(conditions.values()))
                - q["source_averages"][s]["scale-long100k"]["srgb_psnr"]
            )
            < 1e-8
        )
    conditions = sorted(next(iter(quality.values())))
    groups = {
        **{c: [c] for c in conditions},
        "six-noisy": [c for c in conditions if c != "adc-only"],
        "all-seven": conditions,
    }
    for name in args.endpoints:
        scores = source_means(name)

        def avg(source, names):
            return {
                sid: float(np.mean([values[c] for c in names])) for sid, values in source.items()
            }

        result = {
            key: compare_scores(avg(scores, values), avg(quality, values))
            for key, values in groups.items()
        }
        meta = json.loads((root / name / "primary.json").read_bytes())
        out = {
            "checkpoint": meta["checkpoint"],
            "source_rows": meta["observations_sha256"],
            "quality_primary": sha(original),
            "quality_source_deltas": sha(ref_rows),
            "anchoring_trajectory_rows": sha(root / baseline_name / "primary-rows.jsonl.gz"),
            "program": sha(Path(__file__)),
            "conditions": groups,
            "paired_vs_quality": result,
        }
        (root / name / "photo-conditions.json").write_text(json.dumps(out, indent=2) + "\n")
        print(name, result["six-noisy"], flush=True)


if __name__ == "__main__":
    main()
