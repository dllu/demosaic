"""Bind development checkpoints to the same Quality and circular-pupil observations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmark_sensor_backbones import ROOT, digest
from evaluate_packed_research import CANONICAL, INDEX_SHA
from preview_native_backbone import selected_records


def checked(ref):
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Evidence changed: {path}")
    return json.loads(path.read_text())


def quality_scores():
    publication = Path("docs/results/full-corpus-long100k-primary-v1/primary.json")
    q = json.loads(publication.read_text())
    if q["canonical_inputs"]["sha256"] != INDEX_SHA or digest(CANONICAL) != INDEX_SHA:
        raise ValueError("Different canonical observations")
    cases = {Path(r["path"]).parent.name: r for r in checked(q["source_result"])["case_records"]}
    scores = {}
    for selection in selected_records(json.loads(CANONICAL.read_text())["records"]):
        case = checked(cases[f"{selection['stage']}-{selection['batch']:05d}"])
        if case["canonical_arrays"]["sha256"] != selection["arrays"]["sha256"]:
            raise ValueError("Quality observations differ")
        variant = next(v for v in case["variants"] if v["arm"] == "scale-long100k")
        if variant["checkpoint"] != q["models"]["scale-long100k"]["checkpoint"]:
            raise ValueError("Wrong reference weights")
        metric = "srgb_psnr" if selection["stage"] == "photo" else "sensor_psnr"
        for row in variant["rows"]:
            scores[selection["arrays"]["sha256"], row["id"]] = row["metrics"][metric]
    return scores, digest(publication)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    quality, quality_receipt = quality_scores()
    results = []
    for family in ("nafnet", "xrestormer"):
        for path in sorted((ROOT / family).glob("preview-*.json")):
            preview = json.loads(path.read_text())
            step = preview["checkpoint"]["step"]
            receipt_path = path.parent / f"{family}-{step:06d}.json"
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt["sha256"] != preview["checkpoint"]["loaded_sha256"]
                or digest(path.parent / receipt["checkpoint"]) != receipt["sha256"]
            ):
                raise ValueError(f"Checkpoint mismatch: {path}")
            buckets = defaultdict(list)
            for row in preview["rows"]:
                key = row["stage"]
                if key == "photo":
                    key = (
                        row["condition"]
                        if row["condition"] in ("adc-only", "highlights")
                        else "ordinary"
                    )
                buckets[key].append(
                    (
                        row["candidate"],
                        row["circular_pupil"],
                        quality[row["input_sha256"], row["id"]],
                    )
                )
            grouped = {}
            for group, values in buckets.items():
                candidate, circular, baseline = np.mean(values, axis=0)
                grouped[group] = {
                    "count": len(values),
                    "candidate": candidate,
                    "circular_pupil": circular,
                    "quality": baseline,
                    "delta_vs_quality": candidate - baseline,
                    "delta_vs_circular": candidate - circular,
                }
            results.append(
                {
                    "family": family,
                    "step": step,
                    "examples": receipt["examples"],
                    "active_seconds": receipt["active_seconds"],
                    "checkpoint": receipt["sha256"],
                    "preview_sha256": digest(path),
                    "summary": grouped,
                }
            )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "scope": "16-photo development subset and one exposure per camera scene",
                "canonical": INDEX_SHA,
                "quality_publication": quality_receipt,
                "source": digest(__file__),
                "checkpoints": results,
            },
            indent=2,
        )
        + "\n"
    )
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
