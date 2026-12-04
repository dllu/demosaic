"""Compare calibrated reconstructions in native plaque, foliage and type regions."""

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
from report_fixed_qualitative import board
from review_ca_plaque import edge_metrics, residual_offsets
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.optimize import minimize

from demosaic.ca_edges import geometric
from demosaic.color import linear_to_srgb, srgb_to_linear
from demosaic.io import read_raw
from demosaic.lateral_ca import RadialCA

# All coordinates are in the standing native ROI. Use distinct foliage regions
# outside the plaque, and fixed portions of the upper white rim clear of lettering.
REGIONS = {
    "stars": [(178, 42, 121, 37)],
    "date": [(175, 79, 125, 24)],
    "gold lettering": [(108, 116, 262, 45)],
    "white rim": [(165, 30, 143, 11), (166, 39, 12, 54), (297, 39, 12, 54)],
    "wreath": [(15, 9, 59, 70), (333, 10, 75, 67), (51, 202, 74, 37)],
    "shields": [(49, 148, 59, 51), (376, 142, 55, 54)],
}


def linear(path, roi):
    receipt = json.loads(path.with_suffix(".json").read_text())
    a = tifffile.memmap(path)
    x, y, w, h = roi
    if a.shape[:2] != (h, w):
        a = a[y : y + h, x : x + w]
    return a.transpose(2, 0, 1).astype("f") * (receipt["linear_headroom"] / 65535), receipt


def band(image):
    return gaussian_filter(image, 0.70) - gaussian_filter(image, 2.2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("quality", "legacy", "direct", "full", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text())
    scene = registry["scenes"]["plaque"]
    reg = scene["regions"]["celebration"]
    roi = reg["sensor_xywh"]
    x, y, w, h = roi
    direct, meta = linear(args.direct, roi)
    previous, old = linear(args.legacy, roi)
    full, fm = linear(args.full, roi)
    raw_path = Path(meta["input"])
    assert sha(raw_path) == registry["sources"][scene["input"]]["sha256"]
    assert (
        meta["checkpoint_sha256"] == fm["checkpoint_sha256"]
        and meta["joint_ca"]["profile"] == fm["joint_ca"]["profile"]
    )
    raw, _ = read_raw(raw_path)
    raw = np.asarray(raw)[y : y + h, x : x + w]
    quality = tifffile.memmap(args.quality)
    qmeta = json.loads(args.quality.with_suffix(".json").read_text())
    field = RadialCA(**meta["joint_ca"]["profile"])
    pad = field.halo(quality.shape[:2])
    q = quality[y - pad : y + h + pad, x - pad : x + w + pad].transpose(2, 0, 1).astype("f") * (
        qmeta["linear_headroom"] / 65535
    )
    geom = geometric(q, (x - pad, y - pad), roi, quality.shape[:2], field)
    wb = np.array(meta["raw_metadata"]["white_balance"])
    matrix = np.array(meta["raw_metadata"]["camera_to_srgb"])

    def view(im):
        arr = linear_to_srgb(((im.transpose(1, 2, 0) * wb) @ matrix.T * 4).clip(0, 1))
        return Image.fromarray((arr * 255).round().astype("uint8"))

    jpeg = registry["sources"][reg["camera_jpeg"]["source"]]
    assert sha(Path(jpeg["path"])) == jpeg["sha256"]
    Image.MAX_IMAGE_PIXELS = 150_000_000
    u, v, ww, hh = reg["camera_jpeg"]["xywh"]
    with Image.open(jpeg["path"]) as f:
        reference = f.crop((u, v, u + ww, v + hh)).convert("RGB")
    raw_views = {
        "Quality + geometric": geom,
        "Previous material fit": previous,
        "Direct CA": direct,
    }
    views = {k: view(im) for k, im in raw_views.items()}
    views["Camera JPEG"] = reference
    canvas = Image.new("RGB", (2 * w + 6, 2 * (h + 27)), (37, 39, 43))
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    for i, (name, im) in enumerate(views.items()):
        l, t = i % 2 * (w + 6), i // 2 * (h + 27)
        canvas.paste(im, (l, t + 27))
        pen.text(
            (l + 5, t + 4), name + ("   Provia" if name == "Camera JPEG" else "   +2 EV"), font=font
        )
    canvas.save(out / "plaque.png")
    views["Direct CA"].save(out / "direct.png")
    details = []
    detail_labels = {
        "Quality + geometric": "Q + warp",
        "Previous material fit": "Material fit",
        "Direct CA": "Direct CA",
        "Camera JPEG": "JPEG",
    }
    for label, (l, t, ww, hh) in (
        ("Date and top border", (164, 26, 146, 78)),
        ("Gold lettering", (102, 98, 281, 88)),
        ("Wreath above the plaque", (324, 6, 105, 73)),
        ("Right shield and border", (368, 129, 77, 75)),
    ):
        box = (l, t, l + ww, t + hh)
        details.append((label, [(detail_labels[k], im.crop(box)) for k, im in views.items()]))
    board(out / "details.png", details)
    stripe = [
        (name, views[name].crop((164, 26, 310, 104)))
        for name in ("Quality + geometric", "Direct CA", "Camera JPEG")
    ]
    board(out / "readme-plaque.png", [("Union Pacific plaque    native pixels", stripe)])
    # Fit one common photographic-reference registration using ONLY the
    # geometric control at low frequencies. Comparisons themselves are native.
    yy, xx = np.mgrid[:h, :w].astype(float)
    jpeg_lum = np.asarray(srgb_to_linear(np.asarray(reference, dtype="f") / 255)) @ np.array(
        [0.2126, 0.7152, 0.0722]
    )
    lums = {
        k: ((im.transpose(1, 2, 0) * wb) @ matrix.T) @ np.array([0.2126, 0.7152, 0.0722])
        for k, im in raw_views.items()
    }

    def warp(values):
        dx, dy, ax, ay, bx, by = values
        return (
            yy + dy + ay * (xx - w / 2) + by * (yy - h / 2),
            xx + dx + ax * (xx - w / 2) + bx * (yy - h / 2),
        )

    def corr(a, b):
        a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))

    guide = gaussian_filter(lums["Quality + geometric"], 1.8) - gaussian_filter(
        lums["Quality + geometric"], 6
    )
    ref = gaussian_filter(jpeg_lum, 1.8) - gaussian_filter(jpeg_lum, 6)

    def cost(values):
        ry, rx = warp(values)
        ref_val = map_coordinates(ref, (ry[8:-8:3, 8:-8:3], rx[8:-8:3, 8:-8:3]), order=1)
        return 1 - corr(guide[8:-8:3, 8:-8:3], ref_val)

    fit = minimize(
        cost,
        np.zeros(6),
        bounds=[(-6, 6), (-6, 6)] + [(-0.025, 0.025)] * 4,
        method="Powell",
        options={"xtol": 1e-6},
    )
    photographic = band(map_coordinates(jpeg_lum, warp(fit.x), order=3, mode="nearest"))

    def sample(im, boxes):
        return np.concatenate([im[b : b + bh, a : a + bw].ravel() for a, b, bw, bh in boxes])

    metrics = {}
    for k, im in lums.items():
        hp = band(im)
        metrics[k] = {}
        for region, boxes in REGIONS.items():
            values = sample(hp, boxes)
            metrics[k][region] = {
                "rms_dn16": float(np.sqrt((values**2).mean()) * 65535),
                "camera_jpeg_correlation": corr(values, sample(photographic, boxes)),
            }
    shade = {}
    star_masks = []
    for c in reg["star_profile"]["centers_in_crop"]:
        sl = np.s_[42:79, c - 18 : c + 19]
        z = geom[1][sl]
        lo, hi = np.quantile(z, [0.15, 0.95])
        mask = np.zeros((h, w), bool)
        mask[sl] = binary_erosion(z > lo + 0.75 * (hi - lo), iterations=2)
        star_masks.append(mask)
    green = (xx.astype(int) + x + yy.astype(int) + y) % 2 == 1  # RGGB
    assert meta["pattern"] == "RGGB"
    for k, plane in [(k, im[1]) for k, im in raw_views.items()] + [("Observed green CFA", raw)]:
        shade[k] = []
        for mask in star_masks:
            vals = plane[mask & green]
            span = np.diff(np.quantile(vals, [0.1, 0.9])).item()
            shade[k].append(
                {
                    "sites": len(vals),
                    "green_p10_p90_dn16": span * 65535,
                    "mean_green": float(vals.mean()),
                }
            )
    # Cross-check radiometric variation on independently read green sites in
    # the same 2x2 Bayer cell. Both members must lie inside the eroded mask.
    pairs = []
    for mask in star_masks:
        ys, xs = np.nonzero(mask & green & ((yy.astype(int) + y) % 2 == 0))
        inside = mask[ys + 1, xs - 1]
        ys, xs = ys[inside], xs[inside]
        pairs.append(
            {"pairs": len(xs), "green_pair_correlation": corr(raw[ys, xs], raw[ys + 1, xs - 1])}
        )
    row = reg["star_profile"]["row_in_crop"]
    xs = np.arange(178, 301)
    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(9.4, 6.1))
    for ax, (name, im) in zip(axes, raw_views.items()):
        ix = xs[green[row, xs]]
        ax.scatter(
            ix, raw[row, ix], s=9, c="#444444", alpha=0.55, label="Observed green sites", zorder=3
        )
        ax.plot(xs, im[1, row, xs], color="#087657", lw=1.7, label="Reconstructed green")
        ax.set_title(name, loc="left", fontsize=11)
        ax.grid(alpha=0.16)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Native x in plaque crop  ·  sensor row 3601")
    fig.supylabel("Linear camera green")
    fig.tight_layout()
    fig.savefig(out / "star-shading.png", dpi=135)
    plt.close(fig)
    spec = reg["star_profile"]
    edge_rows = [row, *spec["verification_rows"]]
    edges = {}
    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(9.4, 6.1))
    for ax, (name, im) in zip(axes, raw_views.items()):
        for plane, color in enumerate(("#bc352c", "#19734c", "#295fae")):
            ax.plot(xs, im[plane, row, xs] * wb[plane], color=color, lw=1.3, label="RGB"[plane])
        ax.set_title(name, loc="left", fontsize=11)
        ax.grid(alpha=0.16)
        edges[name] = {
            y: [
                edge_metrics(im, y, c, span, sign)
                for c, spans in zip(spec["centers_in_crop"], spec["dark_window_distances"])
                for sign, span in zip((-1, 1), spans)
            ]
            for y in edge_rows
        }
    axes[0].legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel("Native x in plaque crop  ·  sensor row 3601")
    fig.supylabel("White-balanced linear camera RGB")
    fig.tight_layout()
    fig.savefig(out / "star-rgb.png", dpi=135)
    plt.close(fig)
    report = {
        "sources": {"raw": sha(raw_path), "jpeg": jpeg["sha256"], "registry": sha(REGISTRY)},
        "sensor_xywh": roi,
        "camera_jpeg_xywh": reg["camera_jpeg"]["xywh"],
        "star_row": row,
        "display_ev": 2,
        "direct_receipt": meta,
        "previous_receipt": old,
        "quality_receipt": qmeta,
        "full_receipt": fm,
        "full_tiff_sha256": sha(args.full),
        "roi_tiff_sha256": sha(args.direct),
        "full_roi_dn16_rmse": float(np.sqrt(np.mean((full - direct) ** 2)) * 65535),
        "full_roi_dn16_max_abs": float(np.max(abs(full - direct)) * 65535),
        "regions": REGIONS,
        "jpeg_registration": {"parameters": fit.x.tolist(), "correlation": 1 - fit.fun},
        "detail": metrics,
        "star_interior": shade,
        "observed_green_pairs": pairs,
        "raw_green_samples": raw[row, xs[green[row, xs]]].tolist(),
        "row_x": xs.tolist(),
        "linear_camera_rgb": {k: im[:, row, xs].tolist() for k, im in raw_views.items()},
        "edge_metrics": edges,
        "residual_offsets": {k: residual_offsets(im) for k, im in raw_views.items()},
    }
    (out / "plaque.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(metrics, shade, flush=True)


if __name__ == "__main__":
    main()
