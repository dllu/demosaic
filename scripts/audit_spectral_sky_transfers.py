"""Measure how a confined periodic RAW perturbation affects the unchanged side of real sky crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import CACHE, REGISTRY, checked, observation, sha
from scipy.ndimage import gaussian_filter

from demosaic.inference import restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.release_models import checkpoint_path
from demosaic.restore import load_mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--count", type=int, default=6)
    args = p.parse_args()
    registry = json.loads(REGISTRY.read_text())
    loaded = {}
    for label in args.runs:
        file = CACHE / "runs" / label / "receipt.json"
        j = json.loads(file.read_text())
        mode = j["mode"]
        path = checkpoint_path(mode)
        if not path.is_file() or sha(path) != j["checkpoint_sha256"]:
            choices = [
                f
                for f in Path("src/demosaic/weights").glob("*.safetensors")
                if sha(f) == j["checkpoint_sha256"]
            ]
            if len(choices) != 1:
                raise ValueError(f"Missing bound weights for {label}")
            path = choices[0]
        net, _, _ = load_mode(mode, path, j["checkpoint_sha256"])
        loaded[label] = (j, net)
    rows = []
    scenes = [("platform", "station-fit", "overcast-sky"), ("ifc", "iso1600", "open-sky-east")]
    with torch.inference_mode():
        for scene, prior, region in scenes:
            key = f"{scene}/{prior}/{region}"
            spec = registry["scenes"][scene]
            source = registry["sources"][spec["input"]]
            path = checked(Path(source["path"]), source["sha256"])
            raw, col, wb, mat = observation(spec, path)
            clean = np.asarray(raw)
            x, y, w, h = spec["regions"][region]["sensor_xywh"]
            # Extend to the left of the ROI so some continuous cells are measured on both sides of the tile boundary.
            left = x - 128
            top = y - 96
            sl = np.s_[top : y + h + 96, left : x + w]
            yy, xx = np.indices(clean[sl].shape, dtype="f")
            absolute_x = xx + left
            absolute_y = yy + top
            boundary = x + w // 2
            altered = clean.copy()
            colors = col.cpu().numpy().reshape(2, 2)
            nois = registry["profiles"][prior]
            level = max(float(np.median(clean[y : y + h, x : x + w])), 0.0005)
            amplitude = float(max(0.0001, np.sqrt(level * nois["shot"] + nois["read"]) * 0.72))
            ref = {}
            optics = {}
            verify = {}
            for label, (run, net) in loaded.items():
                row = run["cases"][key]
                rdir = CACHE / "runs" / label / key
                ref[label] = np.load(checked(rdir / "linear.npy", row["sensor_chw_sha256"]))
                options = run["policy"].copy()
                if run["mode"] == "unified":
                    from demosaic.unified_inference import camera_prior

                    field, binding = camera_prior(path, clean.shape, row["joint_ca"]["prior"])
                    if (
                        binding["profile"] is not None
                        and json.loads(json.dumps(binding["profile"])) != row["joint_ca"]["profile"]
                    ):
                        raise ValueError(f"Embedded lens metadata changed for {key}")
                    if "saturation_cutoffs_per_phase" in row["joint_ca"]:
                        net.saturation_cutoff = row["joint_ca"]["saturation_cutoffs_per_phase"]
                    options["lens_profile"] = field
                    net.optical_sigma = row["joint_ca"]["blur"]["sigma_rgb_px"]
                if run["mode"] == "spectral-ca":
                    data = row["joint_ca"]["profile"]
                    cls = RadialCA
                    if "translations" in data:
                        from demosaic.optical_calibration import DecenteredCA

                        cls = DecenteredCA
                    options["lens_profile"] = cls(**data)
                    if calibration := row["joint_ca"].get("optical_calibration"):
                        net.calibrated_optics = True
                        net.optical_sigma = calibration["diffraction_sigma_rgb_pixels"]
                opts = dict(**options, wb=wb, matrix=mat, roi=(x, y, w, h), **nois)
                optics[label] = opts
                replay = restore_tiled(net, clean, col, **opts)[0].cpu().numpy()
                verify[label] = float(np.max(abs(replay - ref[label])))
                if verify[label] > 3e-6:
                    raise ValueError(
                        f"Baseline replay differs in {key} for {label}: {verify[label]}"
                    )
            for i in range(args.count):
                rng = np.random.default_rng(419872 + i)
                angle = rng.uniform(0.25, 2.7)
                pitch = rng.uniform(6.5, 12.5)
                carrier = np.cos(
                    2 * np.pi * (absolute_x * np.cos(angle) + absolute_y * np.sin(angle)) / pitch
                    + rng.uniform(-np.pi, np.pi)
                )
                # A digital perturbation of an acquired RAW. Use the same measured noise,
                # camera metadata, field calibration and display settings in both paths.
                delta = (absolute_x < boundary) * carrier * amplitude
                channels = colors[(absolute_y.astype(int) % 2), (absolute_x.astype(int) % 2)]
                altered[sl] = clean[sl] + delta * np.take(np.array([0.75, 1, 0.75]), channels)
                assert np.array_equal(
                    altered[y : y + h, boundary : x + w], clean[y : y + h, boundary : x + w]
                )
                stripe = carrier[y - top : y - top + h, x - left : x - left + w]
                bands = {}
                for label, (run, net) in loaded.items():
                    value = restore_tiled(net, altered, col, **optics[label])[0].cpu().numpy()
                    diff = value[1] - ref[label][1]
                    high = diff - gaussian_filter(diff, 3)
                    bands[label] = {}
                    for name, lo, hi in [
                        ("intact", -60, -18),
                        ("outside-6-12", 6, 12),
                        ("outside-12-24", 12, 24),
                        ("outside-24-48", 24, 48),
                    ]:
                        zone = np.s_[12:-12, w // 2 + lo : w // 2 + hi]
                        t = stripe[zone].ravel().astype("d")
                        t -= t.mean()
                        bands[label][name] = {
                            "signed_transfer": float(
                                t @ diff[zone].ravel() / (amplitude * (t @ t))
                            ),
                            "counterfactual_highpass_dn16": float(
                                np.sqrt(np.mean(high[zone] ** 2)) * 65535
                            ),
                        }
                rows.append(
                    {
                        "case": key,
                        "seed": 419872 + i,
                        "source_sha256": source["sha256"],
                        "sensor_xywh": [x, y, w, h],
                        "amplitude": amplitude,
                        "pitch": pitch,
                        "angle": angle,
                        "baseline_replay_maximum_error": verify,
                        "unchanged_right": True,
                        "metrics": bands,
                    }
                )
            del clean, altered, raw
    result = {
        "code_sha256": sha(Path(__file__)),
        "models": {k: v[0]["checkpoint_sha256"] for k, v in loaded.items()},
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
