"""Bind DNG default crop rectangles and re-bin active sensor pixels on the original CFA grid."""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import rawpy
from corpus_v2_holdouts import Holdouts
from corpus_v2_native import OUT, make, put
from corpus_v2_queue import ROOT, lock, sha

DEST = OUT / "default-crop-v2"


def crop_bounds(tags, visible, sensor_shape):
    top, left, height, width = visible
    if not tags.get("DefaultCropSize") and not tags.get("DefaultCropOrigin"):
        return None
    active = [
        float(n)
        for n in str(tags.get("ActiveArea", f"0 0 {sensor_shape[0]} {sensor_shape[1]}")).split()
    ]
    x, y = map(float, str(tags.get("DefaultCropOrigin", "0 0")).split())
    w, h = map(float, str(tags["DefaultCropSize"]).split())
    t, l, b, r = active
    if (
        not all(math.isfinite(v) for v in [*active, x, y, w, h])
        or min(x, y) < 0
        or min(w, h) <= 0
        or x + w > r - l
        or y + h > b - t
    ):
        raise ValueError("Default crop contradicts DNG active area")
    left0, top0 = max(0, l + x - left), max(0, t + y - top)
    right, bottom = min(width, l + x + w - left), min(height, t + y + h - top)
    x0, y0 = 4 * math.ceil(left0 / 4), 4 * math.ceil(top0 / 4)
    x1, y1 = 4 * math.floor(right / 4), 4 * math.floor(bottom / 4)
    if min(x1 - x0, y1 - y0) <= 0:
        raise ValueError("Empty DNG default crop")
    return [x0, y0, x1 - x0, y1 - y0]


def correct():
    os.umask(0o077)
    DEST.mkdir(exist_ok=True)
    markers = DEST / "outcomes"
    markers.mkdir(exist_ok=True)
    bank = Holdouts(ROOT / "holdouts.json")
    public = json.loads((OUT / "selection.json").read_text())
    binding = {}
    for folder, rows in [
        (OUT / "outcomes", public["approved"] + public["new"]),
        (OUT / "owner", json.loads((OUT / "owner/selection.json").read_text())),
    ]:
        for src in rows:
            base = folder / (src["id"] + ".json")
            old = json.loads(base.read_text())
            original = Path(src["path"])
            if "metadata" not in old or original.suffix.casefold() != ".dng":
                continue
            marker = markers / base.name
            if marker.exists():
                if json.loads(marker.read_text())["parent_sha256"] != sha(base):
                    raise ValueError("Changed native parent")
                binding[src["id"]] = sha(marker)
                continue
            tags = json.loads(
                subprocess.check_output(
                    [
                        "exiftool",
                        "-j",
                        "-n",
                        "-ActiveArea",
                        "-DefaultCropOrigin",
                        "-DefaultCropSize",
                        str(original),
                    ],
                    text=True,
                )
            )[0]
            tags.pop("SourceFile", None)
            with rawpy.imread(str(original)) as decoder:
                s = decoder.sizes
                visible = [s.top_margin, s.left_margin, s.height, s.width]
                sensor_shape = [s.raw_height, s.raw_width]
            receipt = {
                "parent": str(base),
                "parent_sha256": sha(base),
                "source": src,
                "tags": tags,
                "visible": visible,
            }
            try:
                receipt["sensor_shape"] = sensor_shape
                roi = crop_bounds(tags, visible, sensor_shape)
                if old["camera"].upper() == "LEICA Q2" and roi is None:
                    raise ValueError("Missing Leica default crop")
                receipt["sensor_roi_xywh"] = roi
                if roi is None or roi == [0, 0, visible[3] // 4 * 4, visible[2] // 4 * 4]:
                    receipt["status"] = "unchanged"
                else:
                    receipt.update(make(src, original, bank, output=DEST, sensor_roi=roi))
                    if old.get("cache") and receipt.get("cache"):
                        # For a CFA/grid-aligned crop, the fixed bin4 filter must yield
                        # exactly the corresponding pixels of the original float target.
                        x, y, w, h = roi
                        if sha(old["cache"]) != old["cache_sha256"]:
                            raise RuntimeError("Original camera target changed")
                        a = np.load(old["cache"], mmap_mode="r")
                        b = np.load(receipt["cache"], mmap_mode="r")
                        assert np.array_equal(
                            a[y // 4 : (y + h) // 4 - 2, x // 4 : (x + w) // 4 - 2], b
                        )
                        receipt["original_interior_bit_identical"] = True
            except (ValueError, KeyError) as exc:
                receipt.update(status="excluded", reason=str(exc))
            put(marker, receipt)
            binding[src["id"]] = sha(marker)
            print(len(binding), old["camera"], receipt["status"], flush=True)
    put(
        DEST / "receipt.json",
        {
            "code_sha256": sha(__file__),
            "native_code_sha256": sha(Path(make.__code__.co_filename)),
            "policy": "DNG DefaultCropOrigin relative to ActiveArea, intersected with LibRaw visible area, rounded inward to the original 4-pixel lattice.",
            "outcomes": binding,
        },
    )


if __name__ == "__main__":
    with lock(ROOT / "dng-crop.lock"):
        correct()
