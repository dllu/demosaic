"""Compare complete scene-detail stages against one decoded native camera-RGB parent."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile

from demosaic.cfa import PATTERNS
from demosaic.experiments.artifacts import reference
from demosaic.io import read_raw
from demosaic.scene_plane import restore_scene_detail


def run(path, output):
    side = path.with_suffix(".json")
    receipt = json.loads(side.read_text())
    if receipt["raw_metadata"]["flip"] != 0 or receipt["linear_headroom"] != 1:
        raise ValueError("Benchmark expects unrotated camera-linear TIFF at unit headroom")
    raw, meta = read_raw(receipt["input"])
    h, w = raw.shape
    domain = (0, 0, w, h)
    parent = tifffile.memmap(path, mode="r").transpose(2, 0, 1).astype(np.float32) / 65535
    if parent.shape != (3, h, w):
        raise ValueError("TIFF must be a co-registered full frame")
    packed = np.stack(
        [raw[dy : h - h % 2 : 2, dx : w - w % 2 : 2] for dy in range(2) for dx in range(2)]
    )
    binding = reference(path)
    runs = []
    reference_rgb = None
    for backend in (None, "cuda", "cuda", None):
        start = time.monotonic()
        corrected, stats = restore_scene_detail(
            parent,
            packed,
            PATTERNS[meta.pattern],
            domain,
            domain,
            shot=receipt["shot"],
            read=receipt["read"],
            wb=meta.white_balance,
            matrix=meta.camera_to_srgb,
            screen_device=backend,
        )
        seconds = time.monotonic() - start
        if reference_rgb is None:
            reference_rgb = corrected
            counts = stats
        changed = 0
        maximum = 0.0
        for a in range(0, h, 160):
            delta = corrected[:, a : a + 160] - reference_rgb[:, a : a + 160]
            changed += int(np.count_nonzero(delta))
            maximum = max(maximum, float(np.abs(delta).max()))
        record = {
            "backend": backend or "cpu",
            "seconds": seconds,
            "stats": stats,
            "changed_float_samples": changed,
            "max_abs": maximum,
        }
        runs.append(record)
        output.write_text(
            json.dumps(
                {
                    "parent_rgb16": binding,
                    "sidecar": reference(side),
                    "capture": reference(receipt["input"]),
                    "policy": "Same decoded camera RGB16 parent, full-frame output. Times exclude RAF/TIFF decode and the model.",
                    "shots": receipt["shot"],
                    "read": receipt["read"],
                    "samples": parent.size,
                    "runs": runs,
                },
                indent=2,
            )
            + "\n"
        )
        print(record, flush=True)
        if stats != counts or changed:
            raise ValueError("Scene-detail CPU/CUDA outputs differ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tiff", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.tiff, args.output)
