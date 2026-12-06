"""Compare native outputs and tile-shift controls from two implementations of one checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import CACHE, checked, sha
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eager")
    parser.add_argument("compiled")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--compare-grids",
        action="store_true",
        help="Measure tile, overlap and batching effects at otherwise equal precision",
    )
    args = parser.parse_args()
    roots = [CACHE / "runs" / label for label in (args.eager, args.compiled)]
    records = [json.loads((root / "receipt.json").read_text()) for root in roots]
    left, right = records
    for key in ("checkpoint_sha256", "registry_sha256", "references_sha256"):
        if left[key] != right[key]:
            raise ValueError(f"Different {key} in the native executions")
    ignored = {"tile", "overlap", "batch_size"} if args.compare_grids else set()
    policies = [{k: v for k, v in r["policy"].items() if k not in ignored} for r in records]
    if policies[0] != policies[1]:
        raise ValueError("Different policy in the native executions")
    if left["cases"].keys() != right["cases"].keys():
        raise ValueError("Different regions in native executions")
    result = {}
    for key, a in left["cases"].items():
        b = right["cases"][key]
        for field in ("sensor_xywh", "noise", "display_ev", "joint_ca"):
            if a.get(field) != b.get(field):
                raise ValueError(f"Different {field} on {key}")
        metrics = {}
        for filename, digest in (
            ("linear.npy", "sensor_chw_sha256"),
            ("restored.png", "png_sha256"),
            ("shifted.npy", "shifted_sensor_chw_sha256"),
        ):
            if digest not in a and digest not in b:
                continue
            paths = [
                checked(root / key / filename, record["cases"][key][digest])
                for root, record in zip(roots, records)
            ]
            if filename.endswith(".npy"):
                images = [np.load(path).astype("d") for path in paths]
                scale = 65535
            else:
                images = [np.asarray(Image.open(path), dtype="d") for path in paths]
                scale = 1
            if images[0].shape != images[1].shape:
                raise ValueError("Native image size changed")
            delta = scale * (images[0] - images[1])
            metrics[filename] = {
                "rms": float(np.mean(delta**2) ** 0.5),
                "absolute_p99": float(np.quantile(abs(delta), 0.99)),
                "maximum": float(abs(delta).max()),
            }
        result[key] = metrics
    args.output.write_text(
        json.dumps(
            {
                "eager_receipt_sha256": sha(roots[0] / "receipt.json"),
                "compiled_receipt_sha256": sha(roots[1] / "receipt.json"),
                "evaluator_sha256": sha(Path(__file__)),
                "policies": [r["policy"] for r in records],
                "units": "DN16 for linear and shifted arrays, display codes for 8-bit PNGs",
                "cases": result,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
