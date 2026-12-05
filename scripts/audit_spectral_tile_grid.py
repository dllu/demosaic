"""Replay native cab and platform crops with two alternate tile strides on the same sensor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import CACHE, REGISTRY, checked, observation, sha
from score_cab_contrast import measure, spectra

from demosaic.inference import restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.release_models import checkpoint_path
from demosaic.restore import load_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("contrast", type=Path)
    parser.add_argument("runs", nargs="+")
    parser.add_argument(
        "--ifc",
        action="store_true",
        help="Also replay registered tower edges at all three noise priors",
    )
    args = parser.parse_args()
    labels = args.runs
    registry = json.loads(REGISTRY.read_text())
    cab = json.loads(args.contrast.read_text())
    bundle = Path("docs/results/spectral-ca-detail-v1/cab-observations.npz")
    if sha(bundle) != cab["crop_bundle_sha256"]:
        raise ValueError("The independent cab reference bundle changed")
    refs = np.load(bundle)
    scenes = {}
    for name in ["cab", "platform", "ifc"] if args.ifc else ["cab", "platform"]:
        spec = registry["scenes"][name]
        src = registry["sources"][spec["input"]]
        scenes[name] = observation(spec, checked(Path(src["path"]), src["sha256"]))
    keys = [
        *cab["cases"],
        "platform/station-fit/chain-link-fence",
        "platform/station-fit/overcast-sky",
    ]
    if args.ifc:
        keys.extend(
            f"ifc/{iso}/{reg}"
            for iso in ("iso700", "iso1600", "iso2500")
            for reg in ("helipad", "halo", "grid-shift")
        )
    rows = []
    with torch.inference_mode():
        for label in labels:
            runpath = CACHE / "runs" / label
            receipt = json.loads((runpath / "receipt.json").read_text())
            default = checkpoint_path(receipt["mode"])
            candidates = (
                [default]
                if default.is_file() and sha(default) == receipt["checkpoint_sha256"]
                else [
                    p
                    for p in Path("src/demosaic/weights").glob("*.safetensors")
                    if sha(p) == receipt["checkpoint_sha256"]
                ]
            )
            if len(candidates) != 1:
                raise ValueError(f"Missing or ambiguous weights for {label}")
            model, _, _ = load_mode(receipt["mode"], candidates[0], receipt["checkpoint_sha256"])
            for key in keys:
                scene, _, region = key.split("/")
                raw, colors, wb, matrix = scenes[scene]
                data = receipt["cases"][key]
                baseline = np.load(checked(runpath / key / "linear.npy", data["sensor_chw_sha256"]))
                policy = receipt["policy"].copy()
                if receipt["mode"] in ("spectral-ca", "unified"):
                    if receipt["mode"] == "unified":
                        model.optical_sigma = data["joint_ca"]["blur"]["sigma_rgb_px"]
                        if "saturation_cutoffs_per_phase" in data["joint_ca"]:
                            model.saturation_cutoff = data["joint_ca"]["saturation_cutoffs_per_phase"]
                    field = data["joint_ca"]["profile"]
                    policy["lens_profile"] = RadialCA(**field) if field is not None else None
                original = policy["overlap"]
                for overlap in (original, original + 16, original + 32):
                    policy["overlap"] = overlap
                    output = (
                        restore_tiled(
                            model,
                            raw,
                            colors,
                            wb=wb,
                            matrix=matrix,
                            roi=data["sensor_xywh"],
                            **data["noise"],
                            **policy,
                        )[0]
                        .cpu()
                        .numpy()
                    )
                    if overlap == original and np.max(abs(output - baseline)) > 3e-6:
                        raise ValueError("Canonical replay differs")
                    row = {
                        "run": label,
                        "checkpoint": receipt["checkpoint_sha256"],
                        "case": key,
                        "fixed_receipt_sha256": sha(runpath / "receipt.json"),
                        "overlap": overlap,
                        "tile": policy["tile"],
                        "rgb_rms_difference_dn16": float(
                            np.mean((output - baseline) ** 2) ** 0.5 * 65535
                        ),
                    }
                    if scene == "cab":
                        case = cab["cases"][key]
                        reference = refs[f"{region}_reference_rgb"]
                        frequencies = case["frequencies"]
                        metrics = measure(
                            [spectra(reference, frequency) for frequency in frequencies],
                            (),
                            [spectra(output[1], frequency) for frequency in frequencies],
                            case["input_registration_xy"],
                        )[1]
                        row["contrast"] = [v["coherent_relative_contrast"] for v in metrics]
                    rows.append(row)
            del model
    args.output.write_text(
        json.dumps(
            {
                "code_sha256": sha(Path(__file__)),
                "registry_sha256": sha(REGISTRY),
                "cab_observation_sha256": sha(bundle),
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
