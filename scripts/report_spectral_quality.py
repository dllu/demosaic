"""Compare canonical Spectral CA endpoints with their matched parents and the Quality release."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fixed_qualitative import sha


def read(path):
    return json.loads(path.read_text())


def compare_scores(a, b):
    if a.keys() != b.keys():
        raise ValueError("Methods cover different observations")
    keys = sorted(a)
    delta = np.array([a[k] - b[k] for k in keys])
    # The independent sampling unit is a source photograph or an entire camera scene.
    draws = np.random.default_rng(39615).choice(delta, (10000, len(delta)))
    return {
        "units": len(delta),
        "wins": int((delta > 0).sum()),
        "mean_delta_db": float(delta.mean()),
        "paired_95pct": np.percentile(draws.mean(1), [2.5, 97.5]).tolist(),
    }


def read_endpoint(root, name, quality):
    directory = root / name
    primary = read(directory / "primary.json")
    path = directory / "primary-rows.jsonl.gz"
    if (
        sha(path) != primary["observations_sha256"]
        or primary["canonical_sha256"] != quality["canonical_inputs"]["sha256"]
    ):
        raise ValueError(f"Canonical inputs or observations differ for {name}")
    photos = defaultdict(dict)
    cameras = {"known": defaultdict(dict), "unseen": defaultdict(dict)}
    conditions = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            stage = row["stage"]
            if stage == "photo":
                key = (row["pattern"], row["condition"])
                bucket = photos[row["id"]]
                if key in bucket:
                    raise ValueError("Duplicate photographic observation")
                value = row["metrics"]["srgb_psnr"]
                bucket[key] = value
                conditions[key[1]].append(value)
            else:
                bucket = cameras[stage][row["scene"]].setdefault(row["pair"], {})
                if row["id"] in bucket:
                    raise ValueError("Duplicate measured-CFA observation")
                bucket[row["id"]] = row["metrics"]["sensor_psnr"]
    if len(photos) != 427 or any(len(v) != 28 for v in photos.values()):
        raise ValueError("Incomplete photographic panel")
    scores = {
        "photo": {key: np.mean(list(v.values())) for key, v in photos.items()},
        **{
            stage: {
                scene: np.mean([np.mean(list(crops.values())) for crops in pairs.values()])
                for scene, pairs in data.items()
            }
            for stage, data in cameras.items()
        },
    }
    for stage, vals in scores.items():
        if abs(np.mean(list(vals.values())) - primary["means"][stage]) > 1e-7:
            raise ValueError(f"Scene weighting differs on {stage}")
    return scores, {k: np.mean(v) for k, v in conditions.items()}, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("endpoints", nargs="+", help="Completed endpoints, oldest parent first")
    parser.add_argument("--root", type=Path, default=Path("docs/results"))
    parser.add_argument("--independent-donor", help="SHA256 of the independent RGB initialization of the last endpoint")
    args = parser.parse_args()
    if args.independent_donor and (len(args.independent_donor) != 64 or
            any(c not in "0123456789abcdef" for c in args.independent_donor)):
        parser.error("--independent-donor requires a SHA256")
    q_file = args.root / "full-corpus-long100k-primary-v1/primary.json"
    q = read(q_file)
    camera_file = Path(q["camera_summary"]["path"])
    if sha(camera_file) != q["camera_summary"]["sha256"]:
        raise ValueError("Quality camera reference changed")
    quality = {
        "photo": {k: v["scale-long100k"]["srgb_psnr"] for k, v in q["source_averages"].items()},
        **{
            stage: {
                row["scene"]: row["sensor_psnr"]
                for row in panel["scenes"]
                if row["arm"] == "scale-long100k"
            }
            for stage, panel in read(camera_file)["results"].items()
        },
    }
    q_condition = {k: v["scale-long100k"] for k, v in q["per_condition_srgb_PSNR"].items()}
    result = {}
    scored = {}
    parent_name, parent = "Quality", quality
    for name in args.endpoints:
        scores, conditions, receipt = read_endpoint(args.root, name, q)
        result[name] = {
            "parent": parent_name,
            "rows_sha256": receipt["observations_sha256"],
            "checkpoint": receipt["checkpoint"],
            "canonical_means": receipt["means"],
            "against_quality": {k: compare_scores(v, quality[k]) for k, v in scores.items()},
            "against_parent": {k: compare_scores(v, parent[k]) for k, v in scores.items()},
            "condition_deltas_vs_quality": {k: v - q_condition[k] for k, v in conditions.items()},
            "camera_scene_deltas_vs_quality": {
                k: {scene: val - quality[k][scene] for scene, val in scores[k].items()}
                for k in ("known", "unseen")
            },
        }
        scored[name] = scores
        composition = args.root / name / "composition.json"
        if composition.exists():
            record = read(composition)
            if "parent" in record:
                training = read(args.root / name / "training.json")
                if (
                    record["weights"] != receipt["checkpoint"]["sha256"]
                    or record["parent"] != training["parent_ema_sha256"]
                ):
                    raise ValueError(f"Fitted checkpoint or parent differs for {name}")
                digests = {"calibration": record["parent"]}
                result[name]["calibration_parent_sha256"] = record["parent"]
            else:
                digests = {
                    source: record["sources"][source + "_source_sha256"]
                    for source in ("context", "directional", "chromatic")
                }
            components = {}
            for source, digest in digests.items():
                labels = [
                    label for label, row in result.items() if row["checkpoint"]["sha256"] == digest
                ]
                if not labels and source == "calibration":
                    result[name]["calibration_parent_comparison"] = "parent outside this comparison"
                    continue
                if len(labels) != 1:
                    raise ValueError(f"Missing scored {source} component for {name}")
                label = labels[0]
                components[label] = {
                    k: compare_scores(values, scored[label][k]) for k, values in scores.items()
                }
            result[name]["against_composed_parents"] = components
        parent_name, parent = name, scores
    if args.independent_donor:
        last = result[args.endpoints[-1]]
        last["initialization_donor_sha256"] = args.independent_donor
        last["comparison_reference"] = last.pop("parent")
        last["against_reference"] = last.pop("against_parent")
    args.output.write_text(
        json.dumps(
            {
                "quality_sha256": sha(q_file),
                "quality_cameras_sha256": sha(camera_file),
                "evaluator_sha256": sha(Path(__file__)),
                "units": "427 independent sources, 4 known and 5 unseen camera scenes",
                "endpoints": result,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
