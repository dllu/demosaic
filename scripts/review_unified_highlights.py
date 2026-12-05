"""Compare unified restorers on the registered GFX100S ornament highlights at native scale."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from demosaic.io import read_raw
from fixed_qualitative import bayer_crop, checked, display, sha
from report_fixed_qualitative import board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("jpeg", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", nargs=2, action="append", metavar=("LABEL", "FILE"))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    history = Path("docs/comparisons/clipped-lights/ornaments.json")
    reference = json.loads(history.read_text())
    original = reference["modes"]["quality-fixed"]
    raw, meta = read_raw(checked(args.raw, reference["raf_sha256"]))
    Image.MAX_IMAGE_PIXELS = 150_000_000
    jpeg = Image.open(checked(args.jpeg, reference["jpeg_sha256"])).convert("RGB")
    box = reference["screen_sensor_bounds_xywh"]
    x0, y0, width, height = box
    default_stems = {
        "Wide-context parent": "wide",
        "Lens parent": "geometry",
        "Sensor repeats": "repeats",
        "Sensor frame": "frame",
    }
    weight_dir = Path("src/demosaic/weights")
    checkpoints = (
        [(label, Path(path)) for label, path in args.checkpoint]
        if args.checkpoint
        else [
            (label, weight_dir / f"unified-gat-{stem}.safetensors")
            for label, stem in default_stems.items()
        ]
    )
    labels = ["Quality", *(label for label, _ in checkpoints)]
    if len(labels) != len(set(labels)):
        parser.error("Each checkpoint needs a distinct label")
    prior = Path(".cache/ornament-3929")
    earlier_linear = checked(prior / "quality-fixed.tif", original["linear_tiff_sha256"])
    earlier_view = checked(prior / "quality-fixed-srgb.tif", original["srgb_tiff_sha256"])

    def region(path):
        return tifffile.memmap(path)[y0 : y0 + height, x0 : x0 + width]

    previews = {"Quality": region(earlier_view)}
    linear = {"Quality": region(earlier_linear)}
    receipts = {"Quality": original}
    for index, (label, weights) in enumerate(checkpoints):
        stem = f"{index}-{weights.stem}"
        out = args.cache / (stem + ".tiff")
        preview = args.cache / (stem + "-preview.tiff")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "demosaic",
                "infer",
                str(args.raw),
                str(out),
                "--preview",
                str(preview),
                "--mode",
                "unified",
                "--checkpoint",
                str(weights),
                "--roi",
                *map(str, box),
                "--shot",
                str(original["shot"]),
                "--read",
                str(original["read"]),
            ],
            check=True,
        )
        binding = json.loads(out.with_suffix(".json").read_text())
        assert binding["checkpoint_sha256"] == sha(weights)
        assert (binding["shot"], binding["read"]) == (original["shot"], original["read"])
        previews[label] = tifffile.memmap(preview)
        linear[label] = tifffile.memmap(out)
        receipts[label] = dict(
            checkpoint_sha256=sha(weights),
            linear_headroom=binding["linear_headroom"],
            linear_tiff_sha256=sha(out),
            srgb_tiff_sha256=sha(preview),
            optics=binding["joint_ca"],
            shot=binding["shot"],
            read=binding["read"],
        )
    results = {}
    points = [(6032, 6045), (6032, 6044), (6076, 5999), (5948, 6082)]
    rows = []
    for name, pixels in previews.items():
        assert pixels.shape == (height, width, 3)
        results[name] = {
            "all_black_pixels_in_rectangle": int((pixels.max(axis=2) == 0).sum()),
            "points": {
                f"{x},{y}": {
                    "srgb8": np.rint(pixels[y - y0, x - x0] / 257).astype(int).tolist(),
                    "linear_camera_rgb": (
                        linear[name][y - y0, x - x0].astype(float)
                        * receipts[name]["linear_headroom"]
                        / 65535
                    ).tolist(),
                    "normalized_bayer": float(raw[y, x]),
                }
                for x, y in points
            },
        }
    for roi in reference["rois"]:
        x, y, w, h = roi["sensor_xywh"]
        jx, jy, _, _ = roi["jpeg_xywh"]
        panels = [
            (
                "Noisy Malvar",
                display(
                    bayer_crop(raw, roi["sensor_xywh"], meta.white_balance, meta.pattern),
                    meta.white_balance,
                    meta.camera_to_srgb,
                    roi["display_ev"],
                ),
            )
        ]
        for name in previews:
            pixels = previews[name][y - y0 : y - y0 + h, x - x0 : x - x0 + w]
            panels.append((name, Image.fromarray(np.rint(pixels / 257).astype("uint8"))))
        panels.append(("Camera JPEG", jpeg.crop((jx, jy, jx + w, jy + h))))
        rows.append((f"DSCF3929   sensor ({x}, {y})   144 x 112   ISO 640   0 EV", panels))
    image = args.output / "ornament-lights.png"
    board(image, rows)
    result = dict(
        source=reference["capture"],
        source_sha256=reference["raf_sha256"],
        jpeg_sha256=reference["jpeg_sha256"],
        original_receipt_sha256=sha(history),
        regions=reference["rois"],
        sensor_bounds_xywh=box,
        display_ev=0,
        receipts=receipts,
        results=results,
        board_sha256=sha(image),
    )
    (args.output / "ornament-lights.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
