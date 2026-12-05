"""Summarize paired light interventions and blind calibration with source-group intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from fixed_qualitative import sha


def paired(values, baseline):
    delta = np.asarray(values, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(1408315)
    draws = rng.integers(len(delta), size=(4000, len(delta)))
    return {
        "n": len(delta),
        "mean_delta": delta.mean(axis=0).tolist(),
        "paired_95pct": np.percentile(delta[draws].mean(1), [2.5, 97.5], axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    plan = directory.parent / "physical-controls-plan.json"
    names = ("quality", "wide", "geometry", "repeats", "frame")
    inputs = {n: json.loads((directory / (n + ".json")).read_text()) for n in names}
    for case, control, count in [("geometry", "geometry", 32), ("lamps", "quality", 96)]:
        expected = [row["observation_sha256"] for row in inputs[control]["rows"][case]]
        assert len(set(expected)) == count
        for name, record in inputs.items():
            assert record["plan_sha256"] == sha(plan)
            if name == "quality" and case == "geometry":
                continue
            assert [r["observation_sha256"] for r in record["rows"][case]] == expected
    report = {"geometry": {}, "lamps": {}}
    for name, record in inputs.items():
        if "geometry" in record["rows"]:
            rows = record["rows"]["geometry"]
            report["geometry"][name] = geo = {}
            for policy in rows[0]["metrics"]:
                geo[policy] = {}
                for zero in (True, False):
                    keep = [r for r in rows if r["zero_optics"] == zero]
                    group = geo[policy]["zero" if zero else "displaced"] = {"groups": len(keep)}
                    for key in ("epe_rb", "psnr"):
                        values = [r["metrics"][policy][key] for r in keep]
                        group[key] = np.mean(values, axis=0).tolist()
                        if policy == "shared lens":
                            single = [r["metrics"]["single crop"][key] for r in keep]
                            group[key + "_minus_single"] = paired(values, single)
        lamps = record["rows"]["lamps"]
        report["lamps"][name] = photo = {}
        for policy in lamps[0]["metrics"]:
            photo[policy] = metric = {}
            for region in ("near", "mid", "far"):
                metric[region] = {}
                for key in ("change_rms_dn16", "shadow_psnr_change_db"):
                    values = [r["metrics"][policy][region][key] for r in lamps]
                    quality = [
                        r["metrics"]["full"][region][key] for r in inputs["quality"]["rows"]["lamps"]
                    ]
                    result = {
                        "mean": np.mean(values).item(),
                        "p95_abs": np.percentile(np.abs(values), 95).item(),
                        "minus_quality": paired(values, quality),
                    }
                    if name == "frame" and policy != "full":
                        result["minus_intact"] = paired(
                            values, [r["metrics"]["full"][region][key] for r in lamps]
                        )
                    metric[region][key] = result
            metric["lamp_mae"] = np.mean([r["metrics"][policy]["lamp_mae"] for r in lamps]).item()
    report["plan_sha256"] = sha(plan)
    report["bindings"] = {n: r["checkpoint"] for n, r in inputs.items()}
    report["source_sha256"] = {n: sha(directory / (n + ".json")) for n in names}
    report["uncertainty"] = (
        "Pointwise paired bootstrap percentiles over independent lens groups or photographs, "
        "4000 draws. Intervals are descriptive across the table's many comparisons."
    )
    (directory / "paired-controls.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
