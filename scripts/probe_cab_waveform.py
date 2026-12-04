"""Test whether the ISO 6400 CFA samples predict wire shape beyond two sinusoidal periods."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import checked, sha
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter

from demosaic.io import read_raw


def find_wire_phases(raw, sites, window, shot, read):
    """Estimate two noncollinear local phase fields from a single green lattice."""
    mean = gaussian_filter(np.where(sites, raw, 0), 5) / gaussian_filter(sites.astype(float), 5)
    residual = raw - mean
    deviation = np.sqrt(shot * np.maximum(mean, 0) + read)
    spectrum = np.fft.fft2(
        np.where(sites, np.clip(residual, -4 * deviation, 4 * deviation), 0) * window
    )
    h, w = raw.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    allowed = (fx >= 0) & (np.maximum(abs(fx), abs(fy)) < 0.247) & (np.hypot(fx, fy) > 0.035)
    peaks, phases = [], []
    for _ in range(2):
        peak = np.unravel_index(np.argmax(np.where(allowed, abs(spectrum) ** 2, 0)), raw.shape)
        cx, cy = fx[peak], fy[peak]
        peaks.append([float(cx), float(cy)])
        band = np.exp(-0.5 * ((fx - cx) ** 2 + (fy - cy) ** 2) / 0.016**2)
        field = np.fft.ifft2(spectrum * band)
        phases.append(field / np.maximum(abs(field), 1e-15))
        allowed &= abs(fx * cy - fy * cx) > 0.42 * np.hypot(fx, fy) * np.hypot(cx, cy)
    return mean, peaks, phases


def waveform_basis(peaks, phases):
    features, higher = [], []
    for m in range(4):
        for n in range(-3, 4):
            if m == 0 and n <= 0:
                continue
            frequency = np.asarray(peaks).T @ [m, n]
            if np.linalg.norm(frequency) > 0.43 or np.max(abs(frequency)) > 0.40:
                continue
            pattern = phases[0] ** m * phases[1] ** n
            features.extend((pattern.real, pattern.imag))
            higher.extend([abs(m) + abs(n) > 1] * 2)
    return np.stack(features, axis=-1), np.asarray(higher)


def estimate_coefficients(design, response, weights, window):
    design = design - np.average(design, axis=0, weights=weights)
    response = response - np.average(response, weights=weights)
    gram = design.T @ (weights[:, None] * design) + np.eye(design.shape[1]) * 1e-3
    fit = solve(gram, design.T @ (weights * response), assume_a="pos")
    # Account for the Hann weights in the covariance before shrinking complex coefficient pairs.
    inverse = np.linalg.inv(gram)
    covariance = inverse @ (design.T @ ((weights * window)[:, None] * design)) @ inverse
    power = (fit.reshape(-1, 2) ** 2).sum(1)
    noise = np.diag(covariance).reshape(-1, 2).sum(1)
    return fit * np.maximum(0, 1 - 2 * noise / np.maximum(power, 1e-30)).repeat(2)


def measure(raw, green, shot, read):
    row = np.indices(raw.shape)[0]
    window = np.outer(np.hanning(raw.shape[0]), np.hanning(raw.shape[1]))
    folds = np.random.default_rng(218754).integers(0, 4, size=raw.shape)
    result = []
    for phase in (0, 1):
        train = green & (row % 2 == phase)
        mean, peaks, phases = find_wire_phases(raw, train, window, shot, read)
        basis, higher = waveform_basis(peaks, phases)
        signal = raw - mean
        opposite = green & ~train & (window > 0.05)
        variance = shot * np.maximum(mean, 0) + read
        weight = window / np.maximum(variance, 1e-12)
        observed, first_only, extra, weights = [], [], [], []
        for fold in range(4):
            fit = opposite & (folds != fold)
            test = opposite & (folds == fold)
            coefficients = estimate_coefficients(basis[fit], signal[fit], weight[fit], window[fit])
            design = basis[test]
            all_terms = design @ coefficients
            harmonics = design[:, higher] @ coefficients[higher]
            observed.extend(signal[test])
            first_only.extend(all_terms - harmonics)
            extra.extend(harmonics)
            weights.extend(weight[test])
        first_error = np.asarray(observed) - first_only
        full_error = first_error - extra
        gain = np.average(first_error**2 - full_error**2, weights=weights)
        result.append(
            {
                "phase_estimation_row_parity": phase,
                "frequencies_xy": peaks,
                "held_out_measurements": len(observed),
                "higher_order_mse_reduction_dn16_squared": float(gain * 65535**2),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = Path("configs/gfx-green-mesh-20231231.json")
    settings = json.loads(config.read_text())
    src = settings["sources"]["noisy"]
    raw, metadata = read_raw(checked(Path(src["path"]), src["sha256"]))
    root = Path("docs/results/spectral-ca-radiance-v1")
    fixed = root / "fixed-run.json"
    cases = json.loads(fixed.read_text())["cases"]
    obs = Path("docs/results/spectral-ca-detail-v1/cab-observations.npz")
    receipt = {
        "raf_sha256": src["sha256"],
        "fixed_sha256": sha(fixed),
        "source_sha256": sha(Path(__file__)),
        "observation_bundle_sha256": sha(obs),
        "config_sha256": sha(config),
        "cases": {},
    }
    pattern = np.array(list(metadata.pattern)).reshape(2, 2)
    with np.load(obs) as bundle:
        for region in settings["regions"]:
            name = region["name"]
            case = f"cab/iso6400/{name}"
            x, y, w, h = region["noisy_raw_xywh"]
            yy, xx = np.indices((h, w))
            green = pattern[(yy + y) % 2, (xx + x) % 2] == "G"
            sensor = raw[y : y + h, x : x + w]
            # The frozen noisy display is independently demosaiced. Its actually measured
            # green samples must match the decoded RAF, including negative read noise.
            if not np.array_equal(sensor[green], bundle[f"{name}_noisy_rgb"][green]):
                raise ValueError("Measured green samples do not reproduce the frozen crop")
            receipt["cases"][case] = {
                "noise": cases[case]["noise"],
                "measured_green_sites": int(green.sum()),
                "folds": measure(sensor, green, **cases[case]["noise"]),
            }
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
