"""Separate denoiser conditioning from the physical sky prior on held-out RAW regions."""

import argparse
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from fixed_qualitative import CACHE, REGISTRY, checked, display, observation, sha
from report_fixed_qualitative import board
from scipy.ndimage import gaussian_filter

from demosaic.inference import restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.restore import load_mode


def row_differences(raw, pattern, x, y):
    h, w = raw.shape
    h -= h % 2
    w -= w % 2
    phases = [
        raw[j:h:2, i:w:2] for j in (0, 1) for i in (0, 1) if pattern[(y + j) % 2, (x + i) % 2] == 1
    ]
    # Remove smooth shading independently before looking for row-fixed structure.
    a, b = [v - gaussian_filter(v, 3) for v in phases]
    delta = a - b
    return {
        "pairs": int(delta.size),
        "normalized_row_phase_means": [
            [float(np.median(delta[j::period]) / (np.std(delta) + 1e-12)) for j in range(period)]
            for period in (4, 8, 16)
        ],
        "g1_g2_residual_correlation": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("weight", type=Path)
    args = p.parse_args()
    reg = json.loads(REGISTRY.read_text())
    frozen = Path("docs/results/ca-optical-inverse-v1/fixed-run.json")
    fixed = json.loads(frozen.read_text())
    assert sha(args.weight) == fixed["checkpoint_sha256"]
    model, _, policy = load_mode("spectral-ca", args.weight, sha(args.weight))
    if policy != fixed["policy"]:
        raise ValueError("Fixed inference policy changed")
    original = model.backbone.forward
    noise_set = model.backbone.set_noise
    factor = 1.0

    def condition(self, shot, read):
        return noise_set(shot * factor, read * factor)

    def predict(self, packed, variance, *remaining, **kw):
        return original(packed, variance * factor, *remaining, **kw)

    model.backbone.set_noise = MethodType(condition, model.backbone)
    model.backbone.forward = MethodType(predict, model.backbone)
    out = {
        "source_sha256": sha(Path(__file__)),
        "checkpoint_sha256": sha(args.weight),
        "fixed_receipt_sha256": sha(frozen),
        "cases": {},
    }
    rows = []
    for scene, priors, names in [
        ("platform", ["station-fit"], ["overcast-sky", "foliage"]),
        ("ifc", ["iso700", "iso1600", "iso2500"], ["helipad", "open-sky-east"]),
    ]:
        spec = reg["scenes"][scene]
        source = reg["sources"][spec["input"]]
        raw, colors, wb, mat = observation(spec, checked(Path(source["path"]), source["sha256"]))
        for prior in priors:
            for name in names:
                key = f"{scene}/{prior}/{name}"
                r = fixed["cases"][key]
                roi = r["sensor_xywh"]
                x, y, w, h = roi
                boundary = RadialCA(**r["joint_ca"]["profile"])
                base = np.load(
                    checked(
                        CACHE / "runs/ca-optical-inverse-v1" / key / "linear.npy",
                        r["sensor_chw_sha256"],
                    )
                )
                panels = []
                metrics = {}
                for sd in [1.0, 0.7]:
                    factor = sd**2
                    rgb, _ = restore_tiled(
                        model,
                        raw,
                        colors,
                        **r["noise"],
                        matrix=mat,
                        wb=wb,
                        roi=roi,
                        lens_profile=boundary,
                        **policy,
                    )
                    g = rgb[1].numpy()
                    base_green = base[1]
                    if sd == 1.0 and np.max(abs(rgb.numpy() - base)) > 1e-5:
                        raise ValueError(
                            f"Frozen reference differs for {key}: {np.max(abs(rgb.numpy() - base))}"
                        )
                    a = g - gaussian_filter(g, 1.5)
                    ref = base_green - gaussian_filter(base_green, 1.5)
                    metrics[str(sd)] = {
                        "highpass_green_rms_dn16": float(65535 * np.sqrt(np.mean(a * a))),
                        "coherent_highpass_ratio": float(
                            np.sum(a * ref) / (np.sum(ref * ref) + 1e-20)
                        ),
                        "rms_change_dn16": float(65535 * np.sqrt(np.mean((g - base_green) ** 2))),
                    }
                    image = display(rgb, wb, mat, r["display_ev"])
                    if w > 256 or h > 256:
                        image = image.crop(
                            ((w - 192) // 2, (h - 192) // 2, (w + 192) // 2, (h + 192) // 2)
                        )
                    panels.append((f"{sd:.1f} × trunk sigma", image))
                rows.append((key, panels))
                out["cases"][key] = {
                    "sensor_xywh": roi,
                    "source_sha256": source["sha256"],
                    "noise": r["noise"],
                    "ev": r["display_ev"],
                    "metrics": metrics,
                }
                if "sky" in name:
                    out["cases"][key]["sensor_row_check"] = row_differences(
                        np.asarray(raw)[y : y + h, x : x + w], colors.numpy().reshape(2, 2), x, y
                    )
    board(args.output.with_suffix(".png"), rows)
    out["native_board_sha256"] = sha(args.output.with_suffix(".png"))
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
