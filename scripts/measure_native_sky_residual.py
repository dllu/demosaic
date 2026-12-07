"""Measure high-pass residuals and repeating Bayer-grid patterns in the fixed overcast sky."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_sensor_backbones import digest
from scipy.ndimage import gaussian_filter


def measure(fixed, output):
    case = "platform/station-fit/overcast-sky"
    report = json.loads(fixed.read_text())
    results = {}
    for name, run in report["runs"].items():
        base = Path(".cache/fixed-qualitative/runs") / run["label"]
        entry = report["cases"][case][name]
        image = base / case / "linear.npy"
        if (
            digest(base / "receipt.json") != run["receipt_sha256"]
            or digest(image) != entry["sensor_chw_sha256"]
            or entry["sensor_xywh"] != [5800, 1400, 160, 160]
        ):
            raise ValueError(f"Unexpected platform sky reference for {name}")
        data = np.load(image).astype(np.float64) * 65535
        if data.shape != (3, 160, 160):
            raise ValueError("Expected the native sensor RGB crop")
        highpass = data - gaussian_filter(data, sigma=(0, 6, 6))
        energy = np.mean(highpass**2)
        halves = np.split(highpass, 2, axis=1)
        explained = {}
        for period in (2, 4, 8):
            a, b = [h.reshape(3, 80 // period, period, 160 // period, period) for h in halves]
            errors = [
                np.mean((test - train.mean((1, 3), keepdims=True)) ** 2)
                for train, test in ((a, b), (b, a))
            ]
            explained[period] = float(1 - np.mean(errors) / energy) if energy else None
        results[name] = {
            "checkpoint": run["checkpoint_sha256"],
            "sensor_chw_sha256": entry["sensor_chw_sha256"],
            "highpass_rms_dn16": float(np.sqrt(energy)),
            "phase_explained_fraction": explained,
        }
    record = {
        "fixed_sha256": digest(fixed),
        "source_sha256": digest(__file__),
        "case": case,
        "units": "Normalized camera-linear sensor RGB times 65535, before exposure or rendering.",
        "method": "Subtract a per-channel Gaussian smooth of sigma 6 with reflected boundaries. Estimate periodic RGB offsets on one 80-row half and test on the other, then reverse halves. Report 1 minus the mean test MSE divided by the original high-pass energy.",
        "results": results,
    }
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.fixed, args.output)
