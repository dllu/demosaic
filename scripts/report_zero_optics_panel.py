"""Pair a forced-zero lens intervention with the public V7 camera and photo scores."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_packed_research import sha


def read(directory):
    p = directory / "primary-rows.jsonl.gz"
    rec = json.loads((directory / "primary.json").read_text())
    if sha(p) != rec["observations_sha256"]:
        raise ValueError("Primary observation file changed")
    with gzip.open(p, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    return rec, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("intervention", type=Path)
    a = p.parse_args()
    original, old = read(a.control)
    forced, new = read(a.intervention)
    if (
        original["checkpoint"]["sha256"] != forced["checkpoint"]
        or original["canonical_sha256"] != forced["canonical_sha256"]
    ):
        raise ValueError("Unmatched weights or panel")
    values = defaultdict(lambda: defaultdict(list))
    for x, y in zip(old, new, strict=True):
        if {k: v for k, v in x.items() if k != "metrics"} != {
            k: v for k, v in y.items() if k != "metrics"
        }:
            raise ValueError("Unmatched sensor observations")
        photo = x["stage"] == "photo"
        key = "srgb_psnr" if photo else "sensor_psnr"
        if x["metrics"][key] is None and y["metrics"][key] is None:
            continue
        scores = np.array([x["metrics"][key], y["metrics"][key]])
        subject = x["id"] if photo else (x["scene"], x["pair"])
        for group in (x["stage"], x["condition"] if photo else x["scene"]):
            values[group][subject].append(scores)
    rng = np.random.default_rng(12943)
    report = {}
    for name, subjects in values.items():
        scores = np.array([np.mean(v, axis=0) for v in subjects.values()])
        delta = scores[:, 1] - scores[:, 0]
        boot = rng.choice(delta, (10000, len(delta))).mean(1)
        report[name] = dict(
            subjects=len(delta),
            control=float(scores[:, 0].mean()),
            zero=float(scores[:, 1].mean()),
            paired_delta=float(delta.mean()),
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    (a.intervention / "paired.json").write_text(
        json.dumps(
            dict(
                control=sha(a.control / "primary.json"),
                forced=sha(a.intervention / "primary.json"),
                by_condition_or_scene=report,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
