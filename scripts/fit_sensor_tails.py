"""Estimate signed tail frequency and amplitude on admitted low-light paired sensor sites."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from fixed_qualitative import sha


def deviations(arrays, i, rng):
    raw, colors = arrays["packed"][i], arrays["colors"][i]
    target, mask = arrays["sensor_reference"][i], arrays["sensor_mask"][i]
    shot, read = float(arrays["shot"][i].item()), float(arrays["read"][i].item())
    measured, simulated, radiance = [], [], []
    for phase, color in enumerate(colors):
        sites = (color, slice(phase // 2, None, 2), slice(phase % 2, None, 2))
        truth = target[sites]
        median = median_filter(raw[phase], 5, mode="reflect")
        gradient = sum(np.abs(v) for v in np.gradient(median))
        sigma = np.sqrt(shot * np.maximum(median, 0) + read + 1e-10)
        selected = mask[sites] & (truth > 0) & (truth < 0.08) & (gradient < 0.3 * sigma)
        if not selected.any():
            continue
        signal = rng.poisson(np.maximum(truth, 0) / shot) * shot if shot else truth
        null = signal + rng.normal(0, read**0.5, truth.shape)
        scale = np.sqrt(shot * truth[selected] + read + 1e-10)
        measured.extend((raw[phase][selected] - truth[selected]) / scale)
        simulated.extend((null[selected] - truth[selected]) / scale)
        radiance.extend(truth[selected])
    return np.asarray(measured), np.asarray(simulated), radiance, shot, read


def describe(values):
    return {
        "sigma": float(np.std(values)),
        "lt4": int((values < -4).sum()),
        "lt5": int((values < -5).sum()),
        "gt5": int((values > 5).sum()),
        "q001": float(np.quantile(values, 0.001)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--paired", type=Path, default=Path(".cache/unified-v10/data/paired"))
    args = p.parse_args()
    index = args.paired / "index.json"
    sources = json.loads(index.read_text())["shards"]
    rng = np.random.default_rng(10615)
    rows, tails = [], []
    for shard in rng.choice(len(sources), 12, replace=False):
        info = sources[shard]
        path = args.paired / info["file"]
        if sha(path) != info["sha256"]:
            raise ValueError("Paired training shard changed")
        with np.load(path) as source:
            arrays = {
                k: source[k]
                for k in ("packed", "colors", "sensor_reference", "sensor_mask", "shot", "read")
            }
        for i in range(0, len(arrays["packed"]), 4):
            observed, null, signal, shot, read = deviations(arrays, i, rng)
            if len(observed) < 40:
                continue
            rows.append(
                {
                    "shard": info["sha256"],
                    "crop": i,
                    "shot": shot,
                    "read": read,
                    "count": len(observed),
                    "mean": float(np.mean(signal)),
                    "real": describe(observed),
                    "synthetic": describe(null),
                }
            )
            tails.extend(observed[np.abs(observed) > 5])
    count = sum(r["count"] for r in rows)
    summary = {
        kind: {q: sum(r[kind][q] for r in rows) / count for q in ("lt4", "lt5", "gt5")}
        for kind in ("real", "synthetic")
    }
    receipt = {
        "training_index": sha(index),
        "program": sha(Path(__file__)),
        "observations": rows,
        "summary": summary,
        "pixels": count,
    }
    standardized = np.asarray(tails)
    for kind, sign, key in (("negative", -1, "lt5"), ("positive", 1, "gt5")):
        amplitudes = standardized * sign
        receipt[kind] = {
            "probability": max(0, summary["real"][key] - summary["synthetic"][key]),
            "quantiles": np.quantile(amplitudes[amplitudes > 0], np.linspace(0, 1, 33)).tolist(),
        }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
