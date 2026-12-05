"""Compare the blind whole-sensor lens fit to embedded Fuji profiles on the registered RAFs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from demosaic.cfa import color_indices
from demosaic.frame_geometry import measure_frame
from demosaic.io import read_raw
from demosaic.unified_inference import camera_prior, detector_cutoffs, load_unified
from fixed_qualitative import CACHE, REGISTRY, checked, sha


def compare(profile, coeff, hw):
    h, w = hw
    scale = np.hypot(h, w) / 2
    x, y = np.meshgrid(np.linspace(0, w - 1, 65), np.linspace(0, h - 1, 65))
    xy = np.stack((x - w / 2, y - h / 2), axis=-1) / scale
    radius = np.linalg.norm(xy, axis=-1)
    basis = np.stack((xy, xy * radius[..., None] ** 2), axis=-1)
    result = {}
    radii = np.linspace(0, 1, 65)
    for color, channel, c in zip(("red", "blue"), (0, 2), coeff, strict=True):
        expected = np.stack(profile.offset(x, y, hw, channel), axis=-1)
        estimate = basis @ c[:2] + c[2:]
        fit, *_ = np.linalg.lstsq(basis.reshape(-1, 2), expected.reshape(-1), rcond=None)

        def rms(error):
            return float(np.sqrt(np.mean(np.sum(error**2, axis=-1))))

        result[color] = dict(
            blind_rms_difference_px=rms(estimate - expected),
            zero_field_rms_difference_px=rms(expected),
            best_two_term_radial_rms_difference_px=rms(basis @ fit - expected),
            coefficients=c.tolist(),
            manufacturer_radial_displacement_px=(
                np.interp(radii, profile.radii, getattr(profile, color)) * radii * scale
            ).tolist(),
            blind_radial_displacement_px=(radii * c[0] + radii**3 * c[1]).tolist(),
        )
    return dict(radius=radii.tolist(), full_visible_sensor_grid=[65, 65], channels=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.set_num_threads(4)
    registry = json.loads(REGISTRY.read_text())
    model, binding, _ = load_unified(args.weights, sha(args.weights), device=args.device)
    if not getattr(model, "sensor_frame_geometry", False):
        raise ValueError("Expected a sensor-frame endpoint")
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.1), sharex=True, layout="constrained")
    sources = {}
    for (scene, conditioning), ax in zip(
        (("cab", "iso6400"), ("platform", "iso6400"), ("plaque", "plaque-fit"), ("ifc", "iso1600")),
        axes.flat,
        strict=True,
    ):
        src = registry["sources"][registry["scenes"][scene]["input"]]
        path = checked(CACHE / "sources" / Path(src["path"]).name, src["sha256"])
        raw, meta = read_raw(path)
        model.saturation_cutoff = detector_cutoffs(meta)
        noise = registry["profiles"][conditioning]
        model.set_noise(**noise)
        cols = color_indices(meta.pattern, device=args.device)
        with torch.inference_mode():
            coeff = (
                measure_frame(model, torch.from_numpy(raw), cols, raw.shape, (0, 0), args.device)[0]
                .cpu()
                .numpy()
                .astype(float)
            )
        # The estimator saw only the normalized detector samples, CFA layout and noise.
        # Read the embedded displacement table separately and compare in its native convention.
        nominal, details = camera_prior(path, raw.shape, policy="embedded")
        result = compare(nominal, coeff, raw.shape)
        title = next(piece for piece in path.stem.split("_") if piece.startswith("DSCF"))
        ax.set_title(f"{title} · {scene}")
        for name, tone in (("red", "#bf4648"), ("blue", "#216ab2")):
            data = result["channels"][name]
            for key, style, label in (
                ("manufacturer", "-", "Fuji profile"),
                ("blind", "--", "Blind estimate"),
            ):
                ax.plot(
                    result["radius"],
                    data[key + "_radial_displacement_px"],
                    style,
                    color=tone,
                    label=f"{name.title()}, {label}",
                    linewidth=1.7,
                )
        ax.axhline(0, color="gray", linewidth=0.45)
        ax.grid(alpha=0.18)
        sources[scene] = dict(
            raw_sha256=src["sha256"],
            sensor_hw=list(raw.shape),
            profile=details,
            noise=noise,
            study_conditioning=conditioning,
            detector_cutoffs=model.saturation_cutoff,
            **result,
        )
    axes[0, 0].legend(fontsize=7, ncols=2)
    fig.supxlabel("Radius as a fraction of sensor half-diagonal")
    fig.supylabel("Radial displacement from green (sensor px)")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    chart = args.output.with_suffix(".png")
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    record = dict(
        checkpoint_sha256=binding["loaded_sha256"],
        registry_sha256=sha(REGISTRY),
        evaluator_sha256=sha(Path(__file__)),
        chart_sha256=sha(chart),
        device=args.device,
        interpretation="The embedded manufacturer table is a metadata reference. Its agreement "
        "with the blind field does not establish actual optical displacement. Displacement RMS "
        "includes both the radial terms and translation. The displayed radial component excludes translation.",
        scenes=sources,
    )
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
