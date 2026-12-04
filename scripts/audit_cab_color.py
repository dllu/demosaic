"""Compare color modulation with the original ISO 6400 photosites at their detector positions."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import CACHE, checked, sha
from scipy.ndimage import gaussian_filter, map_coordinates

from demosaic.io import read_raw
from demosaic.lateral_ca import RadialCA


def guide_fields(sensor, sites, window, noise, frequencies):
    # The two centers were selected from the noisy Bayer data before these models were trained.
    level = gaussian_filter(np.where(sites, sensor, 0.0), 5) / gaussian_filter(
        sites.astype(float), 5
    )
    sigma = np.sqrt(noise["shot"] * level.clip(0) + noise["read"])
    details = np.where(sites, np.clip(sensor - level, -4 * sigma, 4 * sigma), 0)
    spectrum = np.fft.fft2(details * window)
    fy, fx = np.meshgrid(*(np.fft.fftfreq(n) for n in sensor.shape), indexing="ij")
    fields = []
    for cx, cy in frequencies:
        band = np.exp(-0.5 * ((fx - cx) ** 2 + (fy - cy) ** 2) / 0.016**2)
        signal = np.fft.ifft2(spectrum * band)
        fields.append(signal / np.maximum(abs(signal), 1e-15))
    return fields


def fit(values, sites, design, window, noise):
    # Remove the broad background identically on each set of actual color sites.
    level = gaussian_filter(np.where(sites, values, 0.0), 6) / gaussian_filter(
        sites.astype(float), 6
    )
    mask = sites & (window > 0.05)
    weights = window[mask]
    basis = design[mask]
    variance = np.maximum(noise["shot"] * level[mask] + noise["read"], 1e-12)
    gram = basis.T @ (weights[:, None] * basis)
    operator = np.linalg.solve(gram, basis.T * weights)
    mean = np.average(level[mask], weights=weights)
    coefficients = operator @ (values[mask] - level[mask]) / mean
    # Conditional read/shot uncertainty on a fixed template, before subtraction of the smooth
    # local mean. It does not describe variation between images or independence of a prediction.
    errors = np.sqrt(np.square(operator) @ variance) / mean
    return {
        "fractional_cos_sin": coefficients.reshape(2, 2).tolist(),
        "nominal_sensor_standard_errors": errors.reshape(2, 2).tolist(),
        "weighted_mean": float(mean),
        "sites": int(mask.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    config = Path("configs/gfx-green-mesh-20231231.json")
    cfg = json.loads(config.read_text())
    src = cfg["sources"]["noisy"]
    raw, meta = read_raw(checked(Path(src["path"]), src["sha256"]))
    pattern = np.array(list(meta.pattern)).reshape(2, 2)
    runs = {label: CACHE / "runs" / label for label in args.runs}
    records = {
        label: json.loads((root / "receipt.json").read_text()) for label, root in runs.items()
    }
    band_source = Path("docs/results/spectral-ca-measured-v1/cab-contrast.json")
    historical = json.loads(band_source.read_text())["cases"]
    result = {}
    for region in cfg["regions"]:
        name = region["name"]
        x, y, w, h = region["noisy_raw_xywh"]
        yy, xx = np.indices((h, w))
        window = np.outer(np.hanning(h), np.hanning(w))
        sensor = raw[y : y + h, x : x + w].astype(float)
        cfa = pattern[(y + yy) % 2, (x + xx) % 2]
        for prior in ("iso6400", "station-fit"):
            key = f"cab/{prior}/{name}"
            models = {}
            for label, root in runs.items():
                row = records[label]["cases"][key]
                if row["sensor_xywh"] != [x, y, w, h]:
                    raise ValueError("Different detector coordinates")
                prediction = np.load(checked(root / key / "linear.npy", row["sensor_chw_sha256"]))
                geometry = row.get("joint_ca")
                if geometry:
                    profile = RadialCA(**geometry["profile"])
                    detector = []
                    for channel, values in enumerate(prediction):
                        dx, dy = profile.offset(xx + x, yy + y, raw.shape, channel, inverse=True)
                        detector.append(
                            map_coordinates(values, [yy + dy, xx + dx], order=3, mode="nearest")
                        )
                    prediction = np.stack(detector)
                models[label] = prediction
            noise = row["noise"]
            if any(r["cases"][key]["noise"] != noise for r in records.values()):
                raise ValueError("Different supplied noise")
            folds = []
            for parity in range(2):
                guide = (cfa == "G") & (yy % 2 == parity)
                peaks = historical[key]["frequencies"]
                fields = guide_fields(sensor, guide, window, noise, peaks)
                design = np.stack([v for field in fields for v in (field.real, field.imag)], -1)
                planes = {}
                for channel, letter in enumerate("RGB"):
                    sites = (cfa == letter) & ~guide
                    observed = fit(sensor, sites, design, window, noise)
                    predicted = {}
                    for label, rgb in models.items():
                        p = fit(rgb[channel], sites, design, window, noise)
                        predicted[label] = p["fractional_cos_sin"]
                    planes[letter] = {"observed": observed, "predicted": predicted}
                folds.append(
                    {"guide_green_row_parity": parity, "frequency_xy": peaks, "channels": planes}
                )
            result[key] = {"noise": noise, "xywh": [x, y, w, h], "folds": folds}
    args.output.write_text(
        json.dumps(
            {
                "evaluator_sha256": sha(Path(__file__)),
                "config_sha256": sha(config),
                "band_source_sha256": sha(band_source),
                "raf_sha256": src["sha256"],
                "runs": {
                    k: {
                        "checkpoint_sha256": records[k]["checkpoint_sha256"],
                        "receipt_sha256": sha(v / "receipt.json"),
                    }
                    for k, v in runs.items()
                },
                "basis": "Local phase of two fundamental frequencies estimated only from one green lattice. All amplitudes are fractions of the corresponding plane mean. Red and blue are reprojected to measured detector coordinates for calibrated models. Same-exposure consistency diagnostic; model outputs use the observed RAW.",
                "cases": result,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
