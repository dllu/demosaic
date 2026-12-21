"""Render registered Q2, a7R II and GFX 50R native crops with the same measured noise priors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import bayer_crop, checked, display, sha
from report_fixed_qualitative import board
from research_restore import candidate_mode

from demosaic.ca_direct import capture_field
from demosaic.cfa import color_indices
from demosaic.inference import restore_tiled
from demosaic.io import read_raw
from demosaic.optical_calibration import capture_calibration, embedded_field
from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode
from demosaic.unified_inference import camera_blur, camera_prior, detector_cutoffs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("weight", type=Path)
    p.add_argument(
        "--save-crops", type=Path, help="Archive individual linear and display crops locally"
    )
    p.add_argument(
        "--compare-bundled",
        metavar="LABEL",
        help="Compare a named Unified checkpoint with noisy Malvar, Quality and bundled Unified",
    )
    args = p.parse_args()
    selection = Path("configs/real-camera-qualitative.json")
    data = json.loads(selection.read_text())
    out = {
        "selection_sha256": sha(selection),
        "source_sha256": sha(Path(__file__)),
        "candidate_sha256": sha(args.weight),
        "cases": {},
    }
    mode = candidate_mode(args.weight)
    unified = mode == "unified"
    if args.compare_bundled and (
        not unified or args.compare_bundled in {"Quality", "Unified V7", "Noisy Malvar"}
    ):
        p.error("--compare-bundled needs a Unified checkpoint and a distinct label")
    model, _, policy = load_mode(mode, args.weight, sha(args.weight))
    out["policy"] = policy
    parent_name = (
        "spectral-ca-optical-joint.safetensors" if unified else "spectral-ca-boundary.safetensors"
    )
    parent_path = Path("src/demosaic/weights") / parent_name
    if args.compare_bundled:
        parent_path = checkpoint_path("unified")
        parent, _, parent_policy = load_mode("unified", parent_path, mode_digest("unified"))
        out["labels"] = {"candidate": args.compare_bundled, "parent": "Unified V7"}
    else:
        parent, _, parent_policy = load_mode("spectral-ca", parent_path, sha(parent_path))
    if unified:
        quality, _, quality_policy = load_mode(
            "quality", checkpoint_path("quality"), mode_digest("quality")
        )
        out["quality_sha256"] = mode_digest("quality")
        out["quality_policy"] = quality_policy
    out["parent_policy"] = parent_policy
    out["parent_sha256"] = sha(parent_path)
    boards = []
    for case in data:
        path = checked(Path(case["source"]), case["source_sha256"])
        raw, meta = read_raw(path)
        noise = {k: case[k] for k in ("shot", "read")}
        field = None
        if not args.compare_bundled:
            field, _ = capture_field(path, raw, meta.pattern, **noise, camera=True)
        if unified:
            candidate_field, metadata = camera_prior(path, raw.shape)
            model.optical_sigma, metadata["blur"] = camera_blur(path)
            if getattr(model, "sensor_frame_geometry", False) or getattr(
                model, "calibrated_detector", False
            ):
                model.saturation_cutoff = detector_cutoffs(meta)
                metadata["saturation_cutoffs_per_phase"] = model.saturation_cutoff
            if args.compare_bundled:
                parent.optical_sigma = model.optical_sigma
                parent.saturation_cutoff = detector_cutoffs(meta)
                reference = ("Unified V7", parent, candidate_field, parent_policy)
            else:
                reference = ("Optical Joint", parent, field, parent_policy)
            methods = [
                ("Quality", quality, None, quality_policy),
                reference,
                (args.compare_bundled or "Unified GAT", model, candidate_field, policy),
            ]
            extra = {"unified_prior": metadata}
            refined = None
        else:
            refined, extra = capture_calibration(path, raw, meta.pattern, **noise, standard=field)
            methods = [
                ("Boundary", parent, field, policy),
                ("Optical", model, field, policy),
                ("Calibrated", model, refined, policy),
            ]
        try:
            declared, _ = embedded_field(path, raw.shape)
            yy, xx = np.mgrid[0 : raw.shape[0] : 47, 0 : raw.shape[1] : 47]
            extra["maximum_embedded_offset_px"] = [
                float(np.max(np.hypot(*declared.offset(xx, yy, raw.shape, c)))) for c in (0, 2)
            ]
        except ValueError:
            pass
        desc = {
            "source_sha256": sha(path),
            "noise": noise,
            "display_ev": case["display_exposure"],
            "baseline_profile": vars(field) if field is not None else None,
            "calibrated_profile": vars(refined) if refined is not None else None,
            "calibration": extra,
            "crops": {},
        }
        # The normalized coordinates describe the top-left corner in the full sensor.
        size = case["size"]
        x0 = int(min(raw.shape[1] - size, raw.shape[1] * case["x"])) // 2 * 2
        y0 = int(min(raw.shape[0] - size, raw.shape[0] * case["y"])) // 2 * 2
        known = {
            "private-camera-0": (250, 4054),
            "private-camera-1": (3984, 2978),
            "private-camera-2": (1656, 1552),
        }
        if (x0, y0) != known[case["id"]]:
            raise ValueError("Different sensor rectangle than the frozen full-camera review")
        col = color_indices(meta.pattern)
        for reg in case["regions"]:
            x, y, w, h = reg["xywh"]
            roi = (x0 + x, y0 + y, w, h)
            panels = []
            center = {}
            if args.compare_bundled:
                noisy = bayer_crop(raw, roi, meta.white_balance, meta.pattern)
                panels.append(
                    (
                        "Noisy Malvar",
                        display(
                            noisy, meta.white_balance, meta.camera_to_srgb, case["display_exposure"]
                        ),
                    )
                )
            for label, net, f, options in methods:
                print(case["id"], reg["name"], label, flush=True)
                if not unified:
                    net.calibrated_optics = label == "Calibrated"
                    net.optical_sigma = (
                        extra["diffraction_sigma_rgb_pixels"] if net.calibrated_optics else None
                    )
                image, _ = restore_tiled(
                    net,
                    raw,
                    col,
                    **noise,
                    roi=roi,
                    wb=meta.white_balance,
                    matrix=meta.camera_to_srgb,
                    lens_profile=f,
                    **options,
                )
                panels.append(
                    (
                        label,
                        display(
                            image, meta.white_balance, meta.camera_to_srgb, case["display_exposure"]
                        ),
                    )
                )
                if args.save_crops:
                    folder = args.save_crops / case["id"] / reg["name"]
                    folder.mkdir(exist_ok=True, parents=True)
                    stem = str(len(panels) - 1)
                    np.save(folder / f"{stem}.npy", image.numpy())
                    panels[-1][1].save(folder / f"{stem}.png")

                center[label] = hashlib.sha256(image.numpy().tobytes()).hexdigest()
            boards.append((case["purpose"] + " / " + reg["name"], panels))
            desc["crops"][reg["name"]] = {"sensor_xywh": roi, "native_rgb_f32_sha256": center}
        out["cases"][case["id"]] = desc
    board(args.output.with_suffix(".png"), boards)
    out["png_sha256"] = sha(args.output.with_suffix(".png"))
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
