"""Native star profiles on the protected train plaque. Inputs are public CLI TIFFs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from fixed_qualitative import REGISTRY, sha
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, shift
from scipy.optimize import minimize

from demosaic.ca_edges import geometric
from demosaic.color import linear_to_srgb
from demosaic.lateral_ca import RadialCA


def edge_metrics(image, row, center, half_window, sign):
    # Traverse each edge from dark to light. Median levels on the outer three and
    # central five pixels are fixed by star geometry, independently per channel.
    line = image[:, row, center + sign * np.arange(half_window, -1, -1)]
    low = np.median(line[:, :3], axis=1)
    high = np.median(image[:, row, center - 2 : center + 3], axis=1)
    norm = (line - low[:, None]) / (high - low)[:, None]
    crossing_counts = []

    def crossing(a, threshold):
        indices = np.flatnonzero((a[:-1] < threshold) & (a[1:] >= threshold))
        crossing_counts.append(len(indices))
        if not len(indices):
            raise ValueError(f"Expected one {threshold} crossing, got {indices}")
        i = indices[-1] if threshold == 0.9 else indices[0]
        return i + (threshold - a[i]) / (a[i + 1] - a[i])

    bounds = np.array([[crossing(a, t) for t in (0.1, 0.5, 0.9)] for a in norm])
    # Check for edge-local extrema on each side versus the full flat sample range.
    # Retain signed profiles so small fluctuations and unnormalized tints are visible.
    excursions = []
    for a, (start, _, end) in zip(norm, bounds):
        i, j = int(np.floor(start)), int(np.ceil(end))
        dark, bright = a[: max(2, i - 2)], a[min(len(a) - 3, j + 3) :]
        excursions.append(
            [
                max(0, float(dark.min() - a[max(0, i - 2) : i + 1].min())),
                max(0, float(a[j : j + 3].max() - bright.max())),
                max(0, float(-np.diff(a[i : j + 1]).min())),
            ]
        )
    return {
        "crossing_counts": crossing_counts,
        "max_transition_disagreement": float(
            np.ptp(norm, axis=0)[
                max(0, int(bounds[:, 0].min()) - 1) : int(np.ceil(bounds[:, 2].max())) + 2
            ].max()
        ),
        "extended_reversal": [
            float(
                max(
                    0,
                    -np.diff(
                        a[max(0, int(np.ceil(lo)) - 3) : min(len(a), int(np.ceil(hi)) + 4)]
                    ).min(),
                )
            )
            for a, (lo, _, hi) in zip(norm, bounds)
        ],
        "width_rgb": (bounds[:, 2] - bounds[:, 0]).tolist(),
        "midpoint_spread": float(np.ptp(bounds[:, 1])),
        "undershoot_overshoot_reversal": excursions,
    }


def residual_offsets(camera_rgb):
    """Residual dx,dy from locally registered high-pass linear camera planes."""
    fits = {}
    for name, (x, y, w, h) in {
        "stars": (176, 42, 124, 36),
        "date": (178, 80, 122, 27),
        "main-letters": (107, 111, 263, 55),
        "left-shield": (52, 143, 61, 56),
        "right-shield": (374, 137, 58, 59),
        "whole-plaque": (10, 12, 455, 220),
    }.items():
        region = camera_rgb[:, y - 8 : y + h + 8, x - 8 : x + w + 8]
        band = gaussian_filter(region, (0, 1, 1)) - gaussian_filter(region, (0, 4, 4))
        ref = band[1, 8:-8, 8:-8]

        def estimate(plane, ref):
            def objective(delta):
                v = shift(plane, (-delta[1], -delta[0]), order=3)[8:-8, 8:-8]
                return 1 - (v * ref).sum() / max(np.linalg.norm(v) * np.linalg.norm(ref), 1e-12)

            result = minimize(objective, [0.0, 0.0], bounds=[(-4, 4), (-4, 4)], method="Powell")
            return {
                "rgb_plane_to_green_xy": result.x.tolist(),
                "correlation": float(1 - result.fun),
            }

        fits[name] = {"red": estimate(band[0], ref), "blue": estimate(band[2], ref)}
    return fits


def plot_transitions(images, spec, output):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.7), sharex=True, sharey=True)
    row = spec["row_in_crop"]
    for ax, name in zip(axes, ("Quality + same radial field", "Joint CFA")):
        for center, (left, right) in zip(spec["centers_in_crop"], spec["dark_window_distances"]):
            x = np.arange(center - left, center + right + 1)
            values = images[name][:, row, x]
            white = np.median(images[name][:, row, center - 2 : center + 3], axis=1)
            # Only vertical scaling changes; all three traces keep original pixel positions.
            black = np.column_stack(
                (np.median(values[:, :3], axis=1), np.median(values[:, -3:], axis=1))
            )
            floor = np.where(x[None, :] <= center, black[:, :1], black[:, 1:])
            norm = (values - floor) / (white[:, None] - floor)
            for i, (color, style) in enumerate(
                zip(("#bd342e", "#228446", "#2467ba"), ("-", "--", ":"))
            ):
                ax.plot(
                    x,
                    norm[i],
                    color=color,
                    linestyle=style,
                    lw=1.7,
                    label="RGB"[i] if center == spec["centers_in_crop"][0] else None,
                )
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_ylabel("Fraction of step")
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=3, loc="lower right")
    axes[-1].set_xlabel("Native x within plaque crop")
    fig.tight_layout()
    fig.savefig(output / "transitions.png", dpi=150)
    plt.close(fig)


def read_image(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    return tifffile.memmap(path), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quality", type=Path, required=True, help="Full-frame Quality linear TIFF"
    )
    parser.add_argument(
        "--joint", type=Path, required=True, help="Full frame or registered ROI linear TIFF"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reg = json.loads(REGISTRY.read_text())
    scene = reg["scenes"]["plaque"]
    region = scene["regions"]["celebration"]
    roi = region["sensor_xywh"]
    x, y, w, h = roi
    baseline, st = read_image(args.quality)
    j, sj = read_image(args.joint)
    prof = RadialCA.from_raf(st["input"])
    assert (
        sha(Path(st["input"])) == sha(Path(sj["input"])) == reg["sources"][scene["input"]]["sha256"]
    )
    assert all(st[k] == sj[k] for k in ("mode", "checkpoint_sha256", "shot", "read", "pattern"))
    calibrated = RadialCA(**sj["joint_ca"]["profile"])
    if j.shape == baseline.shape:
        assert sj["joint_ca"]["sensor_xywh"] == [0, 0, j.shape[1], j.shape[0]]
        j = j[y : y + h, x : x + w]
    else:
        assert j.shape == (h, w, 3) and sj["joint_ca"]["sensor_xywh"] == roi
    pad = max(prof.halo(baseline.shape[:2]), calibrated.halo(baseline.shape[:2]))
    q = baseline[y - pad : y + h + pad, x - pad : x + w + pad].transpose(2, 0, 1).astype("f") * (
        st["linear_headroom"] / 65535
    )
    base = geometric(q, (x - pad, y - pad), roi, baseline.shape[:2], prof)
    yy, xx = np.mgrid[pad : pad + h, pad : pad + w]
    empirical = np.stack(
        [
            map_coordinates(q[c], (yy + dy, xx + dx), order=3, mode="nearest")
            for c, (dx, dy) in enumerate(((-1.33, 0.28), (0.0, 0.0), (0.26, -0.05)))
        ]
    )
    images = {
        "Quality + lens profile": base,
        "Quality + measured CA": empirical,
        "Quality + same radial field": geometric(
            q, (x - pad, y - pad), roi, baseline.shape[:2], calibrated
        ),
        "Joint CFA": j.transpose(2, 0, 1).astype("f") * (sj["linear_headroom"] / 65535),
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    spec = region["star_profile"]
    rows = [spec["row_in_crop"], *spec["verification_rows"]]
    metrics = {}
    fig, axes = plt.subplots(len(images), 1, figsize=(10, 8), sharex=True)
    board = Image.new("RGB", (2 * w + 6, 2 * (h + 29)), (33, 36, 40))
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    draw = ImageDraw.Draw(board)
    wb = np.asarray(st["raw_metadata"]["white_balance"])
    matrix = np.asarray(st["raw_metadata"]["camera_to_srgb"])
    profiles = {}
    for (name, image), ax in zip(images.items(), axes):
        by_row = {}
        for row in rows:
            by_row[str(row)] = [
                edge_metrics(image, row, c, s, sig)
                for c, spans in zip(spec["centers_in_crop"], spec["dark_window_distances"])
                for sig, s in zip((-1, 1), spans)
            ]
        metrics[name] = by_row
        # Display actual as-shot white-balanced linear camera RGB on common axes.
        line = image[:, rows[0], 178:301] * wb[:, None]
        profiles[name] = line.tolist()
        for channel, color in enumerate(["#be3232", "#26934d", "#3b70d5"]):
            ax.plot(np.arange(178, 301), line[channel], c=color, lw=1.15, label="RGB"[channel])
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylabel("Linear signal")
        ax.grid(alpha=0.2)
        ax.set_ylim(0, 1.12 * float((base[:, rows[0], 178:301] * wb[:, None]).max()))
        positions = {
            "Quality + measured CA": (0, 1),
            "Quality + same radial field": (0, 0),
            "Joint CFA": (1, 0),
        }
        if name not in positions:
            continue
        col, r = positions[name]
        left, top = col * (w + 6), r * (h + 29)
        srgb = linear_to_srgb(np.clip((image.transpose(1, 2, 0) * wb) @ matrix.T * 4, 0, 1))
        crop = Image.fromarray((255 * srgb).round().astype("uint8"))
        if name == "Joint CFA":
            crop.save(output / "joint.png")
        board.paste(crop, (left, top + 29))
        draw.text((left + 6, top + 4), name + "   +2 EV", font=font)
    jpeg = reg["sources"][region["camera_jpeg"]["source"]]
    ref = Path(jpeg["path"])
    assert sha(ref) == jpeg["sha256"]
    Image.MAX_IMAGE_PIXELS = 150_000_000
    with Image.open(ref) as im:
        left, top, w, h = region["camera_jpeg"]["xywh"]
        board.paste(im.crop((left, top, left + w, top + h)), (w + 6, h + 58))
    draw.text((w + 12, h + 33), "Camera JPEG   Provia", font=font)
    axes[0].legend(ncol=3, loc="upper right")
    axes[-1].set_xlabel(f"Native x within crop, sensor row {y + rows[0]}")
    fig.tight_layout()
    fig.savefig(output / "profiles.png", dpi=145)
    plt.close(fig)
    board.save(output / "plaque.png")
    plot_transitions(images, spec, output)

    def widths(name):
        return np.asarray([[edge["width_rgb"] for edge in metrics[name][str(row)]] for row in rows])

    joint_width = widths("Joint CFA")
    gates = {}
    for name in ("Quality + lens profile", "Quality + measured CA", "Quality + same radial field"):
        ratio = joint_width / widths(name)
        gates[name] = {
            "max_ratio_primary": float(ratio[0].max()),
            "max_ratio_all": float(ratio.max()),
            "passed_under_half": int((ratio < 0.5).sum()),
            "tested": ratio.size,
        }
    report = {
        "registry_sha256": sha(REGISTRY),
        "raw_sha256": reg["sources"][scene["input"]]["sha256"],
        "checkpoint_sha256": st["checkpoint_sha256"],
        "parent_tiff_sha256": sha(args.quality),
        "joint_tiff_sha256": sha(args.joint),
        "parent_receipt": st,
        "joint_receipt": sj,
        "profile_grid_x": list(range(178, 301)),
        "wb_camera_profiles": profiles,
        "metrics": metrics,
        "width_comparisons": gates,
        "residual_registration": {name: residual_offsets(im) for name, im in images.items()},
        "width_units": "native pixels; straight-line interpolation of 10 and 90% crossings",
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name in images:
        edges = metrics[name][str(rows[0])]
        widths = np.array([e["width_rgb"] for e in edges])
        print(
            name,
            "widths",
            widths.round(2),
            "max shift",
            max(e["midpoint_spread"] for e in edges),
            "max excursions",
            np.max([e["undershoot_overshoot_reversal"] for e in edges], axis=(0, 1)),
        )


if __name__ == "__main__":
    main()
