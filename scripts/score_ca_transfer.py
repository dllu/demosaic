"""Frequency-resolved fidelity of an optical reconstruction against an exact sharp target."""

import json
from pathlib import Path

import numpy as np
from fixed_qualitative import sha

BANDS = ((0.05, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.5))


def frequency_bands(target, predictions):
    h, w = target.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    radius = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None])

    def spectrum(image):
        return np.fft.fft2(window * (image - np.average(image, weights=window)))

    truth = spectrum(target)
    predicted = {key: spectrum(image) for key, image in predictions.items()}
    estimates = []
    for low, high in BANDS:
        take = (radius >= low) & (radius < high)
        gt = truth[take]
        power = np.vdot(gt, gt).real
        # Parseval with the actual 2-D taper. One code RMS is the precision floor
        # of this benchmark, independent of the methods under comparison.
        rms = float(np.sqrt(power / (target.size * np.square(window).sum())) * 65535)
        methods = {}
        if rms >= 1:
            for key, pred in predicted.items():
                values = pred[take]
                cross = np.vdot(gt, values).real
                methods[key] = {
                    "signed_transfer": float(cross / power),
                    "relative_error_rms": float(np.linalg.norm(values - gt) / np.sqrt(power)),
                }
        estimates.append(
            {"cycles_per_sensor_pixel": [low, high], "target_rms_dn16": rms, "methods": methods}
        )
    return estimates


def write_report(path, rows, optical_receipt, identities):
    summary = {}
    for kind in ("photo", "procedural"):
        summary[kind] = []
        cases = [row for row in rows if row["kind"] == kind]
        for index, band in enumerate(BANDS):
            select = [
                row["bands"][index]["methods"] for row in cases if row["bands"][index]["methods"]
            ]
            stats = {}
            for key in identities:
                stats[key] = {}
                for metric in ("signed_transfer", "relative_error_rms"):
                    a = np.array([r[key][metric] for r in select])
                    q = np.array([r["Q + geometric"][metric] for r in select])
                    delta = a - q
                    bootstrap = np.random.default_rng(793124).choice(delta, (10000, len(delta)))
                    stats[key][metric] = {
                        "median": float(np.median(a)),
                        "median_paired_difference_vs_quality_geometric": float(np.median(delta)),
                        "paired_95pct_interval": np.percentile(
                            np.median(bootstrap, axis=1), [2.5, 97.5]
                        ).tolist(),
                    }
            summary[kind].append({"band": band, "sources": len(select), "methods": stats})
    result = {
        "optical_receipt_sha256": sha(optical_receipt),
        "metric_source_sha256": sha(Path(__file__)),
        "checkpoints": identities,
        "summary": summary,
        "rows": rows,
        "protocol": "Mean-subtracted, Hann-windowed native green channel against the unclipped exact sharp target. Full 2D FFT. Retain bands with at least one DN16 RMS in the target. Signed transfer is in-phase amplitude relative to target; ideal is one. Error RMS includes amplitude, phase and added noise relative to target band RMS; ideal is zero. Equal-weight source medians and paired source bootstrap.",
    }
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
