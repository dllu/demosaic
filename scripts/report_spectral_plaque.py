"""Recheck type, wreath detail and star shading with the original plaque registration."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import CACHE, REGISTRY, checked, sha
from PIL import Image
from review_direct_plaque import REGIONS, band
from scipy.ndimage import binary_erosion, map_coordinates

from demosaic.color import srgb_to_linear


def sample(image, boxes):
    return np.concatenate([image[y : y + h, x : x + w].ravel() for x, y, w, h in boxes])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("labels", nargs="+")
    args = p.parse_args()
    original = Path("docs/comparisons/direct-ca/plaque.json")
    history = json.loads(original.read_text())
    region = json.loads(REGISTRY.read_text())["scenes"]["plaque"]["regions"]["celebration"]
    x, y, w, h = region["sensor_xywh"]
    yy, xx = np.indices((h, w))
    dx, dy, ax, ay, bx, by = history["jpeg_registration"]["parameters"]
    coords = (
        yy + dy + ay * (xx - w / 2) + by * (yy - h / 2),
        xx + dx + ax * (xx - w / 2) + bx * (yy - h / 2),
    )
    refs = CACHE / "references" / sha(REGISTRY)
    jp = "plaque/celebration/camera-jpeg.png"
    hashes = json.loads((refs / "hashes.json").read_text())
    jpeg = np.asarray(Image.open(checked(refs / jp, hashes[jp])).convert("RGB")) / 255
    luma = np.array([0.2126, 0.7152, 0.0722])
    reference = band(map_coordinates(srgb_to_linear(jpeg) @ luma, coords, order=3, mode="nearest"))
    meta = history["quality_receipt"]["raw_metadata"]
    wb, matrix = np.array(meta["white_balance"]), np.array(meta["camera_to_srgb"])
    masks = []
    case = "plaque/plaque-fit/celebration"

    def linear(label):
        root = CACHE / "runs" / label
        r = json.loads((root / "receipt.json").read_text())
        row = r["cases"][case]
        assert r["registry_sha256"] == sha(REGISTRY) and row["sensor_xywh"] == [x, y, w, h]
        return np.load(checked(root / case / "linear.npy", row["sensor_chw_sha256"])), r, row

    q, _, _ = linear("plaque-v1-quality")
    green = (xx + x + yy + y) % 2 == 1
    for center in region["star_profile"]["centers_in_crop"]:
        sl = np.s_[42:79, center - 18 : center + 19]
        z = q[1][sl]
        lo, hi = np.quantile(z, [0.15, 0.95])
        mask = np.zeros((h, w), bool)
        mask[sl] = binary_erosion(z > lo + 0.75 * (hi - lo), iterations=2)
        masks.append(mask & green)
    scores = {}
    for label in args.labels:
        a, rs, row = linear(label)
        hp = band(((a.transpose(1, 2, 0) * wb) @ matrix.T) @ luma)
        detail = {}
        for name, boxes in REGIONS.items():
            v = sample(hp, boxes)
            ref = sample(reference, boxes)
            detail[name] = {
                "rms_dn16": float(np.mean(v**2) ** 0.5 * 65535),
                "jpeg_correlation": float(np.corrcoef(v, ref)[0, 1]),
            }
        scores[label] = {
            "checkpoint_sha256": rs["checkpoint_sha256"],
            "sensor_chw_sha256": row["sensor_chw_sha256"],
            "regions": detail,
            "star_interior_green_p10_to_p90_dn16": [
                float(np.ptp(np.quantile(a[1][m], [0.1, 0.9])) * 65535) for m in masks
            ],
        }
    args.output.write_text(
        json.dumps(
            {
                "source_receipt_sha256": sha(original),
                "registry_sha256": sha(REGISTRY),
                "evaluator_sha256": sha(Path(__file__)),
                "jpeg_sha256": hashes[jp],
                "jpeg_registration": history["jpeg_registration"],
                "sensor_xywh": [x, y, w, h],
                "star_mask_basis": "frozen Quality green, threshold and two-pixel erosion from the original direct study",
                "green_sites": [int(m.sum()) for m in masks],
                "regions": REGIONS,
                "models": scores,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
