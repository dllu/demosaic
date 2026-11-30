"""Estimate read, row and tail statistics from repeated lens-capped RAWs at one ISO."""

import argparse
import json
import subprocess
from hashlib import file_digest
from pathlib import Path

import numpy as np

from demosaic.dark_frames import measure
from demosaic.io import read_raw
from demosaic.safety import writable_path


def main(paths, output):
    output = writable_path(output)
    if output in {p.resolve() for p in paths} or output.exists():
        raise ValueError("Choose a new calibration JSON outside the input captures")
    if len({p.resolve() for p in paths}) != len(paths) or len(paths) < 20:
        raise ValueError("Supply at least 20 distinct lens-capped exposures")
    exif = json.loads(
        subprocess.check_output(["exiftool", "-json", "-n", "-ExposureTime", *map(str, paths)])
    )
    if (
        len(exif) != len(paths)
        or len({r.get("ExposureTime") for r in exif}) != 1
        or "ExposureTime" not in exif[0]
    ):
        raise ValueError("All frames must report the same exposure time")
    frames, inputs = [], []
    camera = None
    for path in paths:
        with path.open("rb") as handle:
            sha = file_digest(handle, "sha256").hexdigest()
        if sha in {x["sha256"] for x in inputs}:
            raise ValueError("Duplicate exposure bytes")
        raw, meta = read_raw(path)
        identity = (
            meta.camera,
            meta.iso,
            meta.pattern,
            raw.shape,
            meta.black_levels,
            meta.white_levels,
        )
        if meta.iso is None or (camera is not None and identity != camera):
            raise ValueError("Camera, ISO, geometry, black/white levels and CFA must match")
        camera = identity
        height, width = raw.shape
        side = min(512, height // 2 * 2, width // 2 * 2)
        origins = [
            (2 * int((width - side) * x / 4), 2 * int((height - side) * y / 4))
            for y in range(3)
            for x in range(3)
        ]
        frames.append(np.stack([raw[y : y + side, x : x + side].copy() for x, y in origins]))
        inputs.append({"path": str(path), "sha256": sha})
    stack = np.stack(frames)
    observations = [
        {"roi": [x, y, side, side], "phase": i, **measure(stack[:, j, i // 2 :: 2, i % 2 :: 2])}
        for j, (x, y) in enumerate(origins)
        for i in range(4)
    ]
    result = {
        "camera": camera[0],
        "iso": camera[1],
        "cfa": camera[2],
        "exposure_seconds": exif[0]["ExposureTime"],
        "inputs": inputs,
        "observations": observations,
        "units": "black-subtracted normalized camera signal",
        "scope": "Lens cap asserted by caller. Fixed-pattern temporal centering and row-mean removal. Tail fit is approximate. Shot noise requires illuminated flat pairs.",
    }
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("frames", nargs="+", type=Path)
    args = parser.parse_args()
    main(args.frames, args.output)
