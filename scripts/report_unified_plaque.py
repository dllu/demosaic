"""Compare native plaque RGB profiles with equally calibrated post-demosaic correction."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from fixed_qualitative import CACHE, REGISTRY, checked, display, sha
from PIL import Image
from report_fixed_qualitative import board
from report_spectral_plaque import sample
from review_ca_plaque import edge_metrics
from review_direct_plaque import REGIONS, band
from scipy.ndimage import map_coordinates

from demosaic.ca_edges import geometric
from demosaic.color import srgb_to_linear
from demosaic.lateral_ca import RadialCA


def registered_detail(output, curves, jpeg, bindings, wb, matrix, case):
    """Measure regional luminance detail using one calibration and a frozen JPEG alignment."""
    source = Path("docs/comparisons/direct-ca/plaque.json")
    registration = json.loads(source.read_text())["jpeg_registration"]
    ref = np.asarray(Image.open(jpeg).convert("RGB"), dtype=np.float64) / 255
    h, w = ref.shape[:2]
    yy, xx = np.indices((h, w))
    dx, dy, ax, ay, bx, by = registration["parameters"]
    coordinates = (
        yy + dy + ay * (xx - w / 2) + by * (yy - h / 2),
        xx + dx + ax * (xx - w / 2) + bx * (yy - h / 2),
    )
    luma = np.array([0.2126, 0.7152, 0.0722])
    target = band(map_coordinates(srgb_to_linear(ref) @ luma, coordinates, order=3, mode="nearest"))
    detail = {}
    for label, rgb in curves.items():
        hp = band(((rgb.transpose(1, 2, 0) * wb) @ matrix.T) @ luma)
        detail[label] = {}
        for region, boxes in REGIONS.items():
            values, ref_values = sample(hp, boxes), sample(target, boxes)
            detail[label][region] = {
                "rms_dn16": float(np.sqrt(np.mean(values**2)) * 65535),
                "jpeg_correlation": float(np.corrcoef(values, ref_values)[0, 1]),
                "projection_onto_jpeg": float(values @ ref_values / (ref_values @ ref_values)),
            }
    record = dict(
        sensor_xywh=case["sensor_xywh"],
        noise=case["noise"],
        regions=REGIONS,
        white_balance=wb.tolist(),
        camera_to_srgb=matrix.tolist(),
        jpeg_sha256=sha(jpeg),
        bindings=bindings,
        registry_sha256=sha(REGISTRY),
        jpeg_registration_source_sha256=sha(source),
        program_sha256=sha(Path(__file__)),
        band_source_sha256=sha(Path(__file__).with_name("review_direct_plaque.py")),
        detail=detail,
    )
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--candidate-label", default="Unified GAT", help="Name shown in the plots and receipt")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--detail-only",
        action="store_true",
        help="Measure the six registered sign regions against the matched geometric control",
    )
    parser.add_argument("--readme", action="store_true", help="Also render the native README crop")
    parser.add_argument(
        "--display-profiles",
        action="store_true",
        help="Also compare the native display-referred RGB codes with the camera JPEG",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    source = Path("docs/comparisons/celebration/metrics.json")
    historical = json.loads(source.read_text())
    control = checked(
        Path(".cache/DSCF3689-celebration/DSCF3689-quality-linear.tiff"),
        historical["parent_tiff_sha256"],
    )
    meta = json.loads(control.with_suffix(".json").read_text())
    assert meta["checkpoint_sha256"] == historical["checkpoint_sha256"]
    canvas = tifffile.memmap(control)
    spec = json.loads(REGISTRY.read_text())["scenes"]["plaque"]["regions"]["celebration"]
    key = "plaque/plaque-fit/celebration"
    curves, panels, bindings = {}, {}, {}
    for title, label in [("Optical Joint", "ca-optical-joint-v1"), (args.candidate_label, args.label)]:
        run = CACHE / "runs" / label
        receipt = json.loads((run / "receipt.json").read_text())
        case = receipt["cases"][key]
        assert (
            receipt["registry_sha256"] == sha(REGISTRY)
            and case["sensor_xywh"] == spec["sensor_xywh"]
        )
        assert {k: meta[k] for k in ("shot", "read")} == case["noise"]
        curves[title] = np.load(checked(run / key / "linear.npy", case["sensor_chw_sha256"]))
        panels[title] = Image.open(checked(run / key / "restored.png", case["png_sha256"]))
        bindings[title] = {
            "checkpoint": receipt["checkpoint_sha256"],
            "output": case["sensor_chw_sha256"],
            "prior": case["joint_ca"],
        }
    x, y, w, h = spec["sensor_xywh"]
    pad = 24
    raw = (
        np.asarray(canvas[y - pad : y + h + pad, x - pad : x + w + pad])
        .transpose(2, 0, 1)
        .astype("f")
    )
    raw *= meta["linear_headroom"] / 65535
    wb = np.array(meta["raw_metadata"]["white_balance"])
    matrix = np.array(meta["raw_metadata"]["camera_to_srgb"])
    for name, cal in [
        ("Quality + refined CA", historical["joint_receipt"]["joint_ca"]["profile"]),
        ("Quality + EXIF CA", case["joint_ca"].get("exif_profile", case["joint_ca"]["profile"])),
    ]:
        curves[name] = geometric(
            raw, (x - pad, y - pad), (x, y, w, h), canvas.shape[:2], RadialCA(**cal)
        )
        panels[name] = display(torch.from_numpy(curves[name]), wb, matrix, case["display_ev"])
        bindings[name] = {
            "checkpoint": meta["checkpoint_sha256"],
            "output_sha256": sha(control),
            "prior": cal,
        }
    ref = CACHE / "references" / sha(REGISTRY)
    filename = "plaque/celebration/camera-jpeg.png"
    jp = checked(ref / filename, json.loads((ref / "hashes.json").read_text())[filename])
    if args.detail_only:
        registered_detail(args.output / "plaque-detail.json", curves, jp, bindings, wb, matrix, case)
        return
    panels["Camera JPEG"] = Image.open(jp)
    board(
        args.output / "plaque.png",
        [
            (
                "DSCF3689   native sensor pixels   RAW +2 EV",
                [
                    (name, panels[name])
                    for name in ("Quality + EXIF CA", args.candidate_label, "Camera JPEG")
                ],
            )
        ],
    )
    star = spec["star_profile"]
    row = star["row_in_crop"]
    columns = np.array(historical["profile_grid_x"])
    profiles, edges = {}, {}
    names = ["Quality + EXIF CA", "Optical Joint", args.candidate_label]
    fig, axes = plt.subplots(
        len(names), 1, figsize=(9, 5.6), sharex=True, sharey=True, layout="constrained"
    )
    for name, im in curves.items():
        profiles[name] = (im[:, row, columns] * wb[:, None]).tolist()
        edges[name] = {
            r: [
                edge_metrics(im, r, center, half, sign)
                for center, halves in zip(star["centers_in_crop"], star["dark_window_distances"])
                for sign, half in zip((-1, 1), halves)
            ]
            for r in (row, *star["verification_rows"])
        }
    for ax, name in zip(axes, names):
        for signal, color, title in zip(profiles[name], ("#a53529", "#28754e", "#2e5ba0"), "RGB"):
            ax.plot(x + columns, signal, color=color, lw=1.3, label=title)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylabel("Linear signal")
        ax.grid(alpha=0.18)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel(f"Sensor column, row {row + y}")
    fig.savefig(args.output / "star-profiles.png", dpi=145)
    plt.close(fig)
    record = {
        "registry_sha256": sha(REGISTRY),
        "jpeg_sha256": sha(jp),
        "control_receipt": sha(source),
        "bindings": bindings,
        "sensor_xywh": spec["sensor_xywh"],
        "display_ev": case["display_ev"],
        "noise": case["noise"],
        "white_balance": wb.tolist(),
        "camera_to_srgb": matrix.tolist(),
        "columns": (x + columns).tolist(),
        "sensor_row": y + row,
        "profiles": profiles,
        "edges": edges,
        "png_sha256": sha(args.output / "plaque.png"),
    }
    if args.display_profiles:
        display_names = ["Quality + EXIF CA", args.candidate_label, "Camera JPEG"]
        display_curves = {}
        fig, axes = plt.subplots(
            len(display_names), 1, figsize=(9, 5.6), sharex=True, sharey=True, layout="constrained"
        )
        for ax, name in zip(axes, display_names, strict=True):
            codes = np.asarray(panels[name].convert("RGB"))[row, columns].T
            display_curves[name] = codes.tolist()
            for channel, color, signal in zip("RGB", ("#a53529", "#28754e", "#2e5ba0"), codes):
                ax.plot(x + columns, signal, color=color, label=channel, lw=1.3)
            ax.set_title(name + (" as shot" if name == "Camera JPEG" else " at +2 EV"), loc="left", fontsize=10)
            ax.set_ylabel("RGB code")
            ax.set_ylim(0, 255)
            ax.grid(alpha=0.18)
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel(f"Registered column on the RAW sensor, row {y + row}")
        file = args.output / "star-profiles-display.png"
        fig.savefig(file, dpi=145)
        plt.close(fig)
        jx, jy, _, _ = spec["camera_jpeg"]["xywh"]
        record["display_profiles"] = {
            "profiles_rgb8": display_curves,
            "jpeg_columns": (jx + columns).tolist(),
            "jpeg_row": jy + row,
            "png_sha256": sha(file),
            "units": "Rendered 8-bit RGB codes. RAW at +2 EV, original camera JPEG as shot.",
        }
    if args.readme:
        direct = CACHE / "runs/direct-ca-v1-release"
        direct_receipt = json.loads((direct / "receipt.json").read_text())
        direct_case = direct_receipt["cases"][key]
        assert (
            direct_receipt["registry_sha256"] == sha(REGISTRY)
            and direct_case["sensor_xywh"] == case["sensor_xywh"]
            and direct_case["display_ev"] == case["display_ev"]
            and direct_case["noise"] == case["noise"]
        )
        panels["Direct CA"] = Image.open(
            checked(direct / key / "restored.png", direct_case["png_sha256"])
        )
        # Same sensor coordinates as the original README board, cropped without resampling.
        left, top, width, height = 8944, 3567, 146, 78
        box = (left - x, top - y, left - x + width, top - y + height)
        names = ("Quality + EXIF CA", "Direct CA", args.candidate_label, "Camera JPEG")
        preview = args.output / "readme-plaque.png"
        board(
            preview,
            [("DSCF3689   native pixels   RAW +2 EV", [(n, panels[n].crop(box)) for n in names])],
        )
        record["readme"] = {
            "sha256": sha(preview),
            "sensor_xywh": [left, top, width, height],
            "direct_ca_sha256": direct_receipt["checkpoint_sha256"],
        }
    (args.output / "plaque-profiles.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
