"""Align on one green Bayer phase and measure mesh modulation on the other."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from fixed_qualitative import CACHE, REGISTRY, checked, observation, sha
from score_cab_contrast import measure, spectra


def band_contrast(reference, values, directions, shift):
    predicted = [spectra(values, frequency, spacing=2) for frequency in directions]
    _, scores = measure(reference, (), predicted, shift)
    return np.array([s["coherent_relative_contrast"] * 100 for s in scores])


def score_fold(images, reference, discovery, test, directions, noise, generator, redraws):
    def lattice(image, phase):
        dy, dx = phase
        return image[dy::2, dx::2]

    def bands(image):
        return [spectra(image, freq, spacing=2) for freq in directions]

    measured = images["observed"]
    guides = bands(lattice(measured, discovery))
    shift, _ = measure(bands(lattice(reference, discovery)), guides, guides)
    signal = lattice(measured, test)
    independent_reference = lattice(reference, test)
    ref_bands = bands(independent_reference)
    scores = {
        name: band_contrast(ref_bands, lattice(img, test), directions, shift)
        for name, img in images.items()
    }

    # Condition on the registration inferred from the other detector sites.
    deviation = np.sqrt(noise["shot"] * gaussian_filter(signal, 3).clip(0) + noise["read"])
    perturbations = []
    for _ in range(redraws):
        perturbed = signal + deviation * generator.normal(size=signal.shape)
        contrasts = band_contrast(ref_bands, perturbed, directions, shift)
        perturbations.append(contrasts - scores["observed"])
    lower, upper = scores["observed"] - np.quantile(perturbations, [0.975, 0.025], axis=0)

    windows = []
    for y in range(0, signal.shape[0] - 31, 16):
        for x in range(0, signal.shape[1] - 31, 16):
            window = np.s_[y : y + 32, x : x + 32]
            window_ref = bands(independent_reference[window])
            windows.append(
                {
                    "discovery": discovery,
                    "sensor_xywh_in_crop": [2 * x, 2 * y, 64, 64],
                    "contrast": {
                        name: band_contrast(
                            window_ref, lattice(im, test)[window], directions, shift
                        ).tolist()
                        for name, im in images.items()
                    },
                }
            )
    return {
        "discovery": discovery,
        "evaluation": test,
        "shift_sensor_px": shift,
        "contrast": {name: values.tolist() for name, values in scores.items()},
        "conditional_sensor_noise_interval": {"lower": lower.tolist(), "upper": upper.tolist()},
    }, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", action="append", required=True, help="Fixed qualitative run label")
    parser.add_argument("--redraws", type=int, default=384)
    args = parser.parse_args()
    if args.redraws < 2:
        parser.error("--redraws must be at least two")
    registry = json.loads(REGISTRY.read_bytes())
    scene = registry["scenes"]["cab"]
    source = registry["sources"][scene["input"]]
    capture = checked(Path(source["path"]), source["sha256"])
    raw, colors, *_ = observation(scene, capture)
    pattern = colors.numpy().reshape(2, 2)
    bundle = Path("docs/results/spectral-ca-detail-v1/cab-observations.npz")
    manifest = json.loads(bundle.with_suffix(".json").read_bytes())
    registered = np.load(checked(bundle, manifest["bundle_sha256"]))
    cases, windows, identities = {}, {}, {}
    seed = 864130
    generator = np.random.default_rng(seed)

    for name, roi in scene["regions"].items():
        x, y, w, h = roi["sensor_xywh"]
        reference = registered[f"{name}_reference_rgb"]
        assert reference.shape == (h, w)
        phases = [
            (dy, dx) for dy in (0, 1) for dx in (0, 1) if pattern[(y + dy) % 2, (x + dx) % 2] == 1
        ]
        first, second = phases
        directions = [
            (0.1171875, 0.07421875),
            (-0.08984375, 0.0703125 if name.endswith("left") else 0.07421875),
        ]
        for profile in scene["profiles"]:
            case = f"cab/{profile}/{name}"
            inputs = {"observed": np.asarray(raw[y : y + h, x : x + w])}
            digests = {}
            for label in args.run:
                directory = CACHE / "runs" / label
                receipt = json.loads((directory / "receipt.json").read_bytes())
                assert receipt["registry_sha256"] == sha(REGISTRY)
                rec = receipt["cases"][case]
                assert rec["sensor_xywh"] == roi["sensor_xywh"]
                path = checked(directory / case / "linear.npy", rec["sensor_chw_sha256"])
                inputs[label] = np.load(path)[1]
                digests[label] = rec["sensor_chw_sha256"]
                identities[label] = receipt["checkpoint_sha256"]
            folds = []
            windows[case] = []
            noise = registry["profiles"][profile]
            for discovery, test in [(first, second), (second, first)]:
                fold, local = score_fold(
                    inputs, reference, discovery, test, directions, noise, generator, args.redraws
                )
                folds.append(fold)
                windows[case].extend(local)
            cases[case] = {
                "sensor_xywh": roi["sensor_xywh"],
                "reference_xywh": roi["reference_xywh"],
                "shot": noise["shot"],
                "read": noise["read"],
                "directions": directions,
                "restored_arrays": digests,
                "folds": folds,
                "average": {
                    label: np.mean([f["contrast"][label] for f in folds], axis=0).tolist()
                    for label in inputs
                },
            }

    args.output.mkdir(parents=True, exist_ok=True)
    rows = args.output / "windows.json.gz"
    rows.write_bytes(gzip.compress(json.dumps(windows).encode(), mtime=0))
    result = {
        "units": "Percent of the ISO 100 reference contrast, normalized by the mean of each exposure",
        "uncertainty": "Per-fold sensor noise only. Registration, reference exposure and scene motion are held fixed.",
        "registry": sha(REGISTRY),
        "source": source["sha256"],
        "registered_bundle": sha(bundle),
        "reference": registry["sources"]["cab-reference"]["sha256"],
        "weights": identities,
        "program": sha(Path(__file__)),
        "spectral_scoring": sha(Path(__file__).with_name("score_cab_contrast.py")),
        "observations": sha(rows),
        "noise_redraws": args.redraws,
        "seed": seed,
        "cases": cases,
    }
    (args.output / "contrast.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
