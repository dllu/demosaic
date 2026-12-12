"""Trace negative Bayer impulses through frozen NAFNet weights on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_native_cab_specks import specks
from fixed_qualitative import REGISTRY, checked, display, observation, sha
from report_fixed_qualitative import board
from score_cab_contrast import measure, spectra

from demosaic.cfa import pack, unpack
from demosaic.inference import restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.read_likelihood import ReadLikelihood
from demosaic.unified_inference import load_unified

RESULTS = Path("docs/results")
EARLY = RESULTS / "native-nafnet-warm-080000"
LATE = RESULTS / "native-nafnet-warm-corpus-v2-020000"
RUNS = Path(".cache/unified-v11")
CIRCULAR = RESULTS / "circular-pupil-576/checkpoint.json"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_models():
    ids = read(LATE / "shadow-specks/vs-80k.json")
    checkpoints = {
        "80k": (RUNS / "nafnet-warm/nafnet-warm-080000.safetensors", ids["parent_ema_sha256"]),
        "+20k": (
            RUNS / "nafnet-warm-corpus-v2/nafnet-warm-corpus-v2-020000.safetensors",
            ids["candidate_ema_sha256"],
        ),
    }
    return {
        name: load_unified(path, digest, device="cpu")
        for name, (path, digest) in checkpoints.items()
    }


def endpoint(noise):
    a, b = noise["shot"], noise["read"]
    return -(b / a + 0.375 * a)


def read_prior():
    return ReadLikelihood(**json.loads(read(CIRCULAR)["metadata"]["read_likelihood"]))


def marginalize(planes, read_variance):
    return unpack(read_prior().marginalize(pack(planes[:, None]), read_variance))[:, 0]


def cab():
    registry = read(REGISTRY)
    scene = registry["scenes"]["cab"]
    source = registry["sources"][scene["input"]]
    raw, colors, wb, matrix = observation(scene, checked(Path(source["path"]), source["sha256"]))
    fixed = read(EARLY / "fixed-run.json")
    if fixed["registry_sha256"] != sha(REGISTRY):
        raise ValueError("Cab registration changed")
    cases = {key: case for key, case in fixed["cases"].items() if key.startswith("cab/")}
    return raw, colors, wb, matrix, cases


def set_camera(model, case):
    optics = case["joint_ca"]
    model.optical_sigma = optics["blur"]["sigma_rgb_px"]
    model.saturation_cutoff = optics["saturation_cutoffs_per_phase"]
    model.set_noise(**case["noise"])
    return RadialCA(**optics["profile"])


def full_grid(models, out, result):
    """Run each branch at the original tile origins, with one combined ROI per profile."""
    raw, colors, wb, matrix, cases = cab()
    contrast = read(LATE / "cab-review/contrast.json")
    bundle = RESULTS / "spectral-ca-detail-v1/cab-observations.npz"
    images = {}
    records = {}
    left = min(c["sensor_xywh"][0] for c in cases.values())
    top = min(c["sensor_xywh"][1] for c in cases.values())
    right = max(c["sensor_xywh"][0] + c["sensor_xywh"][2] for c in cases.values())
    bottom = max(c["sensor_xywh"][1] + c["sensor_xywh"][3] for c in cases.values())
    roi = (left, top, right - left, bottom - top)
    with np.load(checked(bundle, contrast["crop_bundle_sha256"])) as refs:
        for profile in ("iso6400", "station-fit"):
            group = {k: c for k, c in cases.items() if k.split("/")[1] == profile}
            case = next(iter(group.values()))
            noise = case["noise"]
            floor = endpoint(noise)
            sensors = {
                "original": np.asarray(raw),
                "floor": np.maximum(np.asarray(raw), floor),
                "likelihood": marginalize(torch.as_tensor(raw)[None], noise["read"])[0].numpy(),
            }
            for name, (model, _, policy) in models.items():
                lens = set_camera(model, case)
                for branch, sensor in sensors.items():
                    restored, _ = restore_tiled(
                        model,
                        sensor,
                        colors,
                        wb=wb,
                        matrix=matrix,
                        roi=roi,
                        lens_profile=lens,
                        **noise,
                        **policy,
                    )
                    for key, c in group.items():
                        assert c["joint_ca"] == case["joint_ca"] and c["noise"] == noise
                        x, y, w, h = c["sensor_xywh"]
                        image = restored[:, y - top : y - top + h, x - left : x - left + w]
                        preview = display(image, wb, matrix, c["display_ev"])
                        label = f"{name} {branch}"
                        images.setdefault(key, []).append((label, preview))
                        fixed = contrast["cases"][key]
                        reference = refs[key.split("/")[-1] + "_reference_rgb"]
                        frequencies = fixed["frequencies"]
                        _, metrics = measure(
                            [spectra(reference, f) for f in frequencies],
                            (),
                            [spectra(image[1].numpy(), f) for f in frequencies],
                            fixed["input_registration_xy"],
                        )
                        records.setdefault(key, {})[label] = {
                            "speck_centers_xy": [[x + u, y + v] for v, u in specks(preview)],
                            "wire_contrast": [m["coherent_relative_contrast"] for m in metrics],
                            "raw_changes_above_1_dn16": int(
                                (
                                    np.abs(
                                        sensor[y : y + h, x : x + w]
                                        - sensors["original"][y : y + h, x : x + w]
                                    )
                                    * 65535
                                    > 1
                                ).sum()
                            ),
                            "raw_below_floor": int(
                                (sensors["original"][y : y + h, x : x + w] < floor).sum()
                            ),
                            "floor": floor,
                            "sensor_xywh": c["sensor_xywh"],
                            "display_ev": c["display_ev"],
                            "noise": noise,
                        }
                    print(
                        profile,
                        name,
                        branch,
                        [len(records[k][label]["speck_centers_xy"]) for k in group],
                        flush=True,
                    )
    board(out / "cab.png", [(k + "   +4 EV", panels) for k, panels in sorted(images.items())])
    result.update(
        cases=records,
        board_sha256=sha(out / "cab.png"),
        policy=models["80k"][2],
        registration_sha256=sha(EARLY / "fixed-run.json"),
        contrast_reference_sha256=sha(LATE / "cab-review/contrast.json"),
        likelihood_source_sha256=sha(CIRCULAR),
        read_likelihood=vars(read_prior()),
    )
    write(out / "cab.json", result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    models = load_models()
    result = {
        "program_sha256": sha(Path(__file__)),
        "checkpoints": {name: state["loaded_sha256"] for name, (_, state, _) in models.items()},
        "torch": str(torch.__version__),
        "registry_sha256": sha(REGISTRY),
    }
    full_grid(models, args.output, result)


if __name__ == "__main__":
    main()
