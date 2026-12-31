"""Replay a native backbone on the circular-pupil plaque's frozen full-frame radial field."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from fixed_qualitative import CACHE, REGISTRY, checked, display, observation, sha
from PIL import Image
from report_fixed_qualitative import board
from report_unified_plaque import registered_detail
from review_ca_plaque import edge_metrics
from safetensors import safe_open

from demosaic.directional_nafnet import DirectionalNAFNet
from demosaic.inference import restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.unified_inference import detector_cutoffs, load_unified

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--directional-gain", type=float)
    a = ap.parse_args()
    if a.directional_gain is not None and not 0 <= a.directional_gain <= 1:
        ap.error("Directional gain must be between zero and one")
    a.output.mkdir(exist_ok=True, parents=True)
    refdir = Path("docs/results/circular-pupil-576")
    refpath = refdir / "calibrated-plaque-camera.json"
    reference = json.loads(refpath.read_text())
    fixed = CACHE / "runs/refined-field-v7/receipt.json"
    receipt = json.loads(checked(fixed, reference["parent_policy"]).read_text())
    cfg = json.loads(checked(REGISTRY, receipt["registry_sha256"]).read_text())
    case = receipt["cases"][reference["case"]]
    scene = cfg["scenes"]["plaque"]
    src = cfg["sources"][scene["input"]]
    raw, colors, wb, matrix, metadata = observation(
        scene, checked(Path(src["path"]), reference["source"]), with_metadata=True
    )
    binding = sha(a.checkpoint)
    model, state, policy = load_unified(a.checkpoint, binding)
    if policy != reference["policy"] or list(case["sensor_xywh"]) != reference["sensor_roi"]:
        raise ValueError("Deployment policy or native crop differs from circular-pupil")
    with safe_open(a.checkpoint, framework="pt") as handle:
        attributes = handle.metadata()
    name = attributes["backbone"]
    recipe_path = a.checkpoint.parent / "recipe.json"
    if recipe_path.exists():
        recipe = json.loads(checked(recipe_path, attributes["recipe"]).read_text())
        name = recipe.get("run_name", name)
    label = f"{name} · {state['step']:,} updates · {binding[:8]}"
    if a.directional_gain is not None:
        if not isinstance(model, DirectionalNAFNet):
            raise ValueError("Gain sweep requires a directional head")
        model.directional_gain = a.directional_gain
        label += f" · gain {a.directional_gain:g}"
    prior = case["joint_ca"]
    model.optical_sigma = prior["blur"]["sigma_rgb_px"]
    model.saturation_cutoff = detector_cutoffs(metadata)
    field = RadialCA(**prior["profile"])
    with torch.inference_mode():
        result, _ = restore_tiled(
            model,
            raw,
            colors,
            wb=wb,
            matrix=matrix,
            roi=case["sensor_xywh"],
            **case["noise"],
            lens_profile=field,
            **policy,
        )
    array = result.cpu().numpy()
    linear = a.output / "calibrated-plaque-linear.npy"
    np.save(linear, array)
    candidate = display(result.cpu(), wb, matrix, case["display_ev"])
    panels = {}
    for old, title in (
        ("Quality + geometric CA", "Quality + geometric CA"),
        ("Unified, calibrated CA and diffraction", "Circular-pupil"),
        ("Straight-out-of-camera JPEG", "Camera JPEG"),
    ):
        rec = reference["inputs"][old]
        srcpath = checked(Path(rec["path"]), rec["sha256"])
        with Image.open(srcpath) as im:
            panels[title] = (im.crop(rec["crop"]) if rec["crop"] else im).convert("RGB")
    panels = {
        "Quality + geometric CA": panels["Quality + geometric CA"],
        "Circular-pupil": panels["Circular-pupil"],
        label: candidate,
        "Camera JPEG": panels["Camera JPEG"],
    }
    png = a.output / "calibrated-plaque.png"
    board(png, [("Union Pacific plaque", [(name, im)]) for name, im in panels.items()])
    region = scene["regions"]["celebration"]["star_profile"]
    row = region["row_in_crop"]
    profiles = {
        r: [
            edge_metrics(array, r, c, d, side)
            for c, pair in zip(
                region["centers_in_crop"], region["dark_window_distances"], strict=True
            )
            for side, d in zip((-1, 1), pair, strict=True)
        ]
        for r in (row, *region["verification_rows"])
    }
    baseline_profiles = json.loads((refdir / "calibrated-star-row.json").read_text())
    if baseline_profiles["parent"] != sha(refpath) or baseline_profiles["row"] != row:
        raise ValueError("Different registered star row")
    x = np.asarray(baseline_profiles["columns"])
    fig, axes = plt.subplots(
        4, 1, figsize=(8.5, 7.3), layout="constrained", sharex=True, sharey=True
    )
    rgb = {}
    for ax, (name, img) in zip(axes, panels.items(), strict=True):
        values = np.asarray(img)[row, x]
        rgb[name] = values.tolist()
        for i, color in enumerate(("#b73436", "#24723d", "#3756a4")):
            ax.plot(x, values[:, i], color=color, lw=1.1, label="RGB"[i])
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(alpha=0.17)
    axes[0].legend(ncols=3, frameon=False, loc="lower right")
    axes[-1].set_xlabel("Native column in plaque crop")
    fig.supylabel("Rendered RGB code")
    figure = a.output / "calibrated-star-row.png"
    fig.savefig(figure, dpi=145)
    plt.close(fig)
    jp = Path(reference["inputs"]["Straight-out-of-camera JPEG"]["path"])
    registered_detail(
        a.output / "calibrated-plaque-detail.json",
        {label: array},
        jp,
        {label: binding},
        np.asarray(wb),
        np.asarray(matrix).reshape(3, 3),
        case,
    )
    record = {
        "checkpoint": binding,
        "learner": label,
        **({"directional_gain": a.directional_gain} if a.directional_gain is not None else {}),
        "step": state["step"],
        "reference": sha(refpath),
        "fixed_prior_receipt": sha(fixed),
        "source_sha256": src["sha256"],
        "source": src["path"],
        "noise": case["noise"],
        "sensor_xywh": case["sensor_xywh"],
        "raw_display_ev": case["display_ev"],
        "camera_jpeg_display": "as captured",
        "policy": policy,
        "supplied_radial_field": prior["profile"],
        "supplied_sigma_rgb_px": model.optical_sigma,
        "detector_cutoffs": model.saturation_cutoff,
        "reference_images": reference["inputs"],
        "linear_sha256": sha(linear),
        "board_sha256": sha(png),
        "row_plot_sha256": sha(figure),
        "row": row,
        "display_columns": x.tolist(),
        "display_rgb": rgb,
        "linear_edges": profiles,
        "width_px": float(np.median([e["width_rgb"] for e in profiles[row]])),
        "midpoint_spread_px": float(np.median([e["midpoint_spread"] for e in profiles[row]])),
        "evaluator_sha256": sha(Path(__file__)),
    }
    (a.output / "calibrated-plaque.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
