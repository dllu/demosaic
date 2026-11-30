"""Collect fresh-process 102 MP timings and compare every exported RGB16 sample."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from demosaic.experiments.artifacts import reference


def pixels(first, second):
    a, b = [tifffile.memmap(p, mode="r") for p in (first, second)]
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype != np.uint16:
        raise ValueError("TIFFs must have identical native 16-bit geometry")
    sums = np.zeros(65536, dtype=np.int64)
    for y in range(0, len(a), 64):
        delta = np.abs(a[y : y + 64].astype(np.int32) - b[y : y + 64].astype(np.int32))
        sums += np.bincount(delta.ravel(), minlength=len(sums))
    count = sums.sum()
    return {
        "shape": a.shape,
        "count": int(count),
        "changed": int(count - sums[0]),
        "mae": float(np.dot(np.arange(len(sums)), sums) / count),
        "maximum": int(np.flatnonzero(sums)[-1]),
        "p99": int(np.searchsorted(sums.cumsum(), 0.99 * count)),
    }


def main(tiffs, times, out):
    report = {}
    for name in ("base", "fpn", "graph"):
        records = []
        for i in range(1, 4):
            stem = f"{name}-{i}"
            side = tiffs / (stem + ".json")
            run = json.loads(side.read_text())
            source = Path(run["input"])
            wall = times / (stem + ".wall")
            if name == "base" and i == 1:
                baseline = run
            if any(
                run[k] != baseline[k]
                for k in (
                    "input",
                    "checkpoint_sha256",
                    "tile",
                    "overlap",
                    "batch_size",
                    "shot",
                    "read",
                    "linear_headroom",
                )
            ):
                raise ValueError("Unmatched runs")
            records.append(
                {
                    "wall_seconds": float(wall.read_text()),
                    "wall": reference(wall),
                    "sidecar": reference(side),
                    "tiled_seconds": run["seconds"],
                    "raw": source.name,
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "plan": run["tensorrt"]["plans"],
                    "graphs": run.get("cuda_tile_graphs", 0),
                }
            )
        report[name] = {
            "records": records, "median_wall": float(np.median([r["wall_seconds"] for r in records]))
        }
    for name, control in (("fpn", "base"), ("graph", "fpn")):
        report[name]["rgb16_against_" + control] = pixels(
            tiffs / (control + "-1.tif"), tiffs / (name + "-1.tif")
        )
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tiffs", type=Path)
    p.add_argument("timings", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.tiffs, a.timings, a.out)
