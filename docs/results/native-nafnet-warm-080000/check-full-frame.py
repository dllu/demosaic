"""Compare a timed, full-size TIFF with the matching fixed-grid linear crops."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
from fixed_qualitative import REGISTRY, checked, sha

from demosaic.io import rgb16_strips


def check(timing, tiff, replay):
    bench = json.loads(timing.read_text())
    file_hash = sha(tiff)
    export = next(
        r for r in bench["exports"] if r["mode"] == "unified" and r["tiff_sha256"] == file_hash
    )
    meta = export["receipt"]
    registry = json.loads(REGISTRY.read_text())
    fixed = json.loads((replay / "receipt.json").read_text())
    scene = registry["scenes"][bench["scene"]]
    assert bench["source_sha256"] == registry["sources"][scene["input"]]["sha256"]
    assert fixed["registry_sha256"] == sha(REGISTRY)
    assert fixed["checkpoint_sha256"] == bench["checkpoint"] == meta["checkpoint_sha256"]
    assert fixed["unified_neural_engine"]["sha256"] == meta["unified_neural_engine"]["sha256"]
    assert all(meta[k] == fixed["policy"][k] for k in ("tile", "overlap", "batch_size"))
    assert meta["raw_metadata"]["flip"] == 0
    image = tifffile.memmap(tiff, mode="r")
    assert image.dtype == np.uint16 and list(image.shape) == export["shape"]
    rows = {}
    for key, case in fixed["cases"].items():
        if key.split("/")[0] != bench["scene"]:
            continue
        if any(np.float32(case["noise"][k]) != np.float32(meta[k]) for k in ("shot", "read")):
            continue
        assert case["joint_ca"] == meta["joint_ca"]
        linear = np.load(checked(replay / key / "linear.npy", case["sensor_chw_sha256"]))
        x, y, w, h = case["sensor_xywh"]
        encoded = b"".join(rgb16_strips(linear.transpose(1, 2, 0), 128, meta["linear_headroom"]))
        expected = np.frombuffer(encoded, dtype=np.uint16).reshape(h, w, 3)
        observed = image[y : y + h, x : x + w]
        diff = observed.astype(np.int32) - expected
        rows[key] = {
            "xywh": [x, y, w, h],
            "linear_sha256": case["sensor_chw_sha256"],
            "full_frame_crop_sha256": hashlib.sha256(observed.tobytes()).hexdigest(),
            "roi_export_sha256": hashlib.sha256(encoded).hexdigest(),
            "samples": diff.size,
            "unequal_samples": int(np.count_nonzero(diff)),
            "max_abs_tiff_codes": int(np.abs(diff).max()),
        }
    if not rows:
        raise ValueError("No fixed crop shares this export's noise conditioning")
    return {
        "checkpoint": bench["checkpoint"],
        "tiff_sha256": file_hash,
        "timing_sha256": sha(timing),
        "replay_sha256": sha(replay / "receipt.json"),
        "program_sha256": sha(Path(__file__)),
        "headroom": meta["linear_headroom"],
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("timing", "tiff", "replay", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.timing, args.tiff, args.replay), indent=2) + "\n")
