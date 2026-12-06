"""Measure coherent wire contrast at the registered cab crops against the separate ISO 100 exposure."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import CACHE, sha
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize


def spectra(values, frequency, *, spacing=1):
    """Fourier coefficients inside a fixed band in cycles per native sensor pixel."""
    h, w = values.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fy, fx = np.meshgrid(np.fft.fftfreq(h, d=spacing), np.fft.fftfreq(w, d=spacing), indexing="ij")
    mask = np.hypot(fx - frequency[0], fy - frequency[1]) < 0.022
    detail = values - gaussian_filter(values, 6 / spacing)
    f = np.fft.fft2(detail * win) / win.sum()
    return f[mask], fx[mask], fy[mask], float((values * win).sum() / win.sum())


def measure(refs, observations, predictions, shift=None):
    # One joint translation for both families, estimated from the noisy input and
    # the independent reference only. The model cannot choose a favorable phase.
    def rotate(v, xy):
        return v[0] * np.exp(2j * np.pi * (v[1] * xy[0] + v[2] * xy[1]))

    def error(xy):
        return -sum(
            np.vdot(rotate(o, xy), r[0]).real / (np.linalg.norm(o[0]) * np.linalg.norm(r[0]))
            for o, r in zip(observations, refs)
        )

    if shift is None:
        shift = minimize(error, [0.0, 0.0], bounds=[(-3, 3), (-3, 3)], method="Powell").x
    shift = np.asarray(shift)
    scores = []
    for pred, r in zip(predictions, refs):
        a = rotate(pred, shift)
        cross = np.vdot(r[0], a).real
        power = np.vdot(r[0], r[0]).real
        abs_gain = cross / power
        scores.append(
            {
                "coherent_relative_contrast": float(abs_gain * r[3] / pred[3]),
                "absolute_linear_amplitude_ratio": float(abs_gain),
                "phase_correlation": float(
                    cross / (np.linalg.norm(a) * np.linalg.norm(r[0]) + 1e-18)
                ),
                "band_rms_ratio": float(np.linalg.norm(a) / np.linalg.norm(r[0]) * r[3] / pred[3]),
            }
        )
    return shift.tolist(), scores


def spatial_checks(reference, prediction, frequencies, shift):
    """Preserve the input-only registration in every window and at all higher frequencies."""
    windows = []
    for y in range(0, 97, 32):
        for x in range(0, 97, 32):
            cut = np.s_[y : y + 64, x : x + 64]
            refs = [spectra(reference[cut], f) for f in frequencies]
            predictions = [spectra(prediction[cut], f) for f in frequencies]
            _, metrics = measure(refs, (), predictions, shift)
            windows.append({"xywh": [x, y, 64, 64], "directions": metrics})
    harmonic = {}
    for name, f in [
        ("second_1", 2 * np.array(frequencies[0])),
        ("second_2", 2 * np.array(frequencies[1])),
        ("sum", np.add(*frequencies)),
        ("difference", np.subtract(*frequencies)),
    ]:
        _, m = measure([spectra(reference, f)], (), [spectra(prediction, f)], shift)
        harmonic[name] = m[0]
    return {"windows": windows, "higher_frequencies": harmonic}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True)
    p.add_argument(
        "--spatial-checks",
        action="store_true",
        help="Score local windows and higher harmonics with the frozen translation",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = Path("configs/gfx-green-mesh-20231231.json")
    conf = json.loads(cfg.read_text())
    source = (
        Path(__file__).resolve().parents[1]
        / "docs/results/spectral-ca-detail-v1/cab-observations.npz"
    )
    provenance = json.loads(source.with_suffix(".json").read_text())
    if sha(source) != provenance["bundle_sha256"] or sha(cfg) != provenance["config_sha256"]:
        raise ValueError("Cab contrast observations or geometry differ from the frozen reference")
    a = np.load(source)
    report = {
        "config_sha256": sha(cfg),
        "input_sha256": provenance["input_npz_sha256"],
        "crop_bundle_sha256": provenance["bundle_sha256"],
        "bands_radius": 0.022,
        "cases": {},
    }
    for reg in conf["regions"]:
        name = reg["name"]
        # Input-only 256px green-phase frequency selections published before this study.
        freq = [
            (0.1171875, 0.07421875),
            (-0.08984375, 0.0703125 if name.endswith("left") else 0.07421875),
        ]
        reference = a[f"{name}_reference_rgb"]
        ref = [spectra(reference, f) for f in freq]
        obs = [spectra(a[f"{name}_noisy_rgb"], f) for f in freq]
        for prior in ("iso6400", "station-fit"):
            case = f"cab/{prior}/{name}"
            out = {
                "frequencies": freq,
                "roi": reg["noisy_raw_xywh"],
                "iso100_roi": reg["reference_raw_xywh"],
                "models": {},
            }
            shift, raw = measure(ref, obs, obs)
            out["input_registration_xy"] = shift
            out["noisy_malvar"] = raw
            for label in args.run:
                run = CACHE / "runs" / label
                rs = json.loads((run / "receipt.json").read_text())
                record = rs["cases"][case]
                path = run / case / "linear.npy"
                if sha(path) != record["sensor_chw_sha256"]:
                    raise ValueError("Mismatched sensor output")
                im = np.load(path)[1]
                _, metrics = measure(ref, obs, [spectra(im, f) for f in freq], shift)
                out["models"][label] = {
                    "metrics": metrics,
                    "sensor_sha256": sha(path),
                    "checkpoint": rs["checkpoint_sha256"],
                }
                if args.spatial_checks:
                    out["models"][label].update(spatial_checks(reference, im, freq, shift))
            report["cases"][case] = out
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report["cases"].items():
        print(
            k,
            {
                label: [round(m["coherent_relative_contrast"] * 100, 1) for m in r["metrics"]]
                for label, r in v["models"].items()
            },
        )


if __name__ == "__main__":
    main()
