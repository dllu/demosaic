"""Measure paired linear-SNR changes on exactly the same 427-photo RAW observations as Quality."""

import argparse
import gzip
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from fixed_qualitative import checked, sha
from report_spectral_quality import compare_scores


def key(row):
    return row["id"], row["condition"], row["pattern"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    root = Path("docs/results")
    quality_file = root / "full-corpus-long100k-primary-v1/primary.json"
    quality = json.loads(quality_file.read_text())
    record = quality["archive"]
    archive = checked(Path(record["path"]), record["sha256"])
    with tarfile.open(archive) as tar:
        data = tar.extractfile("collector-result.json").read()
    if (
        hashlib.sha256(data).hexdigest()
        != quality["archive_member_sha256"]["collector-result.json"]
    ):
        raise ValueError("Quality collector record changed")
    base, inputs = {}, {}
    for binding in json.loads(data)["case_records"]:
        if not Path(binding["path"]).parent.name.startswith("photo-"):
            continue
        case = json.loads(checked(Path(binding["path"]), binding["sha256"]).read_text())
        variant = next(v for v in case["variants"] if v["arm"] == "scale-long100k")
        if variant["checkpoint"] != quality["models"]["scale-long100k"]["checkpoint"]:
            raise ValueError("Quality weights changed")
        for row in variant["rows"]:
            if row["kind"] != "photo":
                continue
            index = key(row)
            if index in base:
                raise ValueError("Duplicate observation")
            base[index] = row["metrics"]["linear_psnr"]
            inputs[index] = case["canonical_arrays"]["sha256"]
    if len(base) != 427 * 4 * 7:
        raise ValueError("Missing Quality observations")
    endpoints = {}
    for label in args.runs:
        primary = json.loads((root / label / "primary.json").read_text())
        scores = {}
        path = checked(root / label / "primary-rows.jsonl.gz", primary["observations_sha256"])
        with gzip.open(path, "rt") as f:
            for line in f:
                row = json.loads(line)
                if row["stage"] != "photo":
                    continue
                index = key(row)
                if index in scores or row["input_sha256"] != inputs[index]:
                    raise ValueError("Different input or duplicate")
                scores[index] = row["metrics"]["linear_psnr"]
        if scores.keys() != base.keys():
            raise ValueError("Panel mismatch")
        summary = {}
        conditions = sorted({i[1] for i in base})
        for condition in [*conditions, "all"]:
            source = defaultdict(list)
            for index, baseline in base.items():
                if condition == "all" or index[1] == condition:
                    source[index[0]].append(scores[index] - baseline)
            grouped = {k: float(np.mean(v)) for k, v in source.items()}
            summary[condition] = compare_scores(grouped, dict.fromkeys(grouped, 0.0))
        endpoints[label] = {
            "observations_sha256": sha(path),
            "checkpoint_sha256": primary["checkpoint"]["sha256"],
            "summary": summary,
        }
    args.output.write_text(
        json.dumps(
            {
                "quality_sha256": sha(quality_file),
                "quality_archive_sha256": sha(archive),
                "evaluator_sha256": sha(Path(__file__)),
                "measurement": "Linear PSNR difference equals the total linear SNR difference because each method sees the same target and normalization. Four CFA patterns are averaged within each source and condition before resampling the 427 photographs. This is independent of the separate repeated-exposure estimator.",
                "endpoints": endpoints,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
