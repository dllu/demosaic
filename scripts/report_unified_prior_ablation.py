"""Compare a photographic restoration with the embedded CA prior supplied and withheld."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from fixed_qualitative import CACHE, REGISTRY, checked, display, sha
from report_fixed_qualitative import board
from review_ca_plaque import edge_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("embedded", type=Path, help="CLI linear TIFF for the registered crop")
    parser.add_argument("blind", type=Path, help="Identical export with --ca-prior blind")
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text())
    scene = registry["scenes"]["plaque"]
    crop = scene["regions"]["celebration"]
    stars = crop["star_profile"]
    x, y, w, h = crop["sensor_xywh"]
    fixed = json.loads((args.output / "fixed-run.json").read_text())
    assert fixed["registry_sha256"] == sha(REGISTRY)
    case = fixed["cases"]["plaque/plaque-fit/celebration"]
    panels, summaries, sources = [], {}, {}
    for mode, path in [("embedded", args.embedded), ("blind", args.blind)]:
        receipt = path.with_suffix(".json")
        meta = json.loads(receipt.read_text())
        assert meta["joint_ca"]["prior"] == mode
        assert meta["checkpoint_sha256"] == fixed["checkpoint_sha256"]
        assert all(meta[k] == v for k, v in case["noise"].items())
        assert meta["sensor_roi"]["xywh"] == [x, y, w, h]
        checked(Path(meta["input"]), registry["sources"][scene["input"]]["sha256"])
        if mode == "blind":
            previous = sources["embedded"]["export"]
            assert previous["raw_metadata"] == meta["raw_metadata"]
            assert previous["joint_ca"]["blur"] == meta["joint_ca"]["blur"]
        wb = meta["raw_metadata"]["white_balance"]
        matrix = meta["raw_metadata"]["camera_to_srgb"]
        rgb = tifffile.imread(path)
        assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint16
        image = rgb.transpose(2, 0, 1).astype("f") * (meta["linear_headroom"] / 65535)
        edges = {}
        for row in (stars["row_in_crop"], *stars["verification_rows"]):
            metrics = [
                edge_metrics(image, row, center, half, sign)
                for center, halves in zip(
                    stars["centers_in_crop"], stars["dark_window_distances"], strict=True
                )
                for sign, half in zip((-1, 1), halves, strict=True)
            ]
            edges[row] = {
                "median_width": float(np.median([m["width_rgb"] for m in metrics])),
                "median_rgb_spread": float(np.median([m["midpoint_spread"] for m in metrics])),
                "max_excursions": np.max(
                    [m["undershoot_overshoot_reversal"] for m in metrics], axis=(0, 1)
                ).tolist(),
                "edges": metrics,
            }
        panels.append(
            (
                mode.capitalize() + " CA",
                display(torch.from_numpy(image), wb, matrix, case["display_ev"]),
            )
        )
        summaries[mode] = edges
        sources[mode] = dict(tiff_sha256=sha(path), receipt_sha256=sha(receipt), export=meta)
    reference = CACHE / "references" / sha(REGISTRY)
    filename = "plaque/celebration/camera-jpeg.png"
    jpeg = checked(
        reference / filename, json.loads((reference / "hashes.json").read_text())[filename]
    )
    panels.append(("Camera JPEG", Image.open(jpeg)))
    out = args.output / "plaque-prior-ablation.png"
    board(out, [("DSCF3689   native sensor pixels   RAW +2 EV", panels)])
    record = dict(
        program_sha256=sha(Path(__file__)),
        source_sha256=registry["sources"][scene["input"]]["sha256"],
        checkpoint_sha256=fixed["checkpoint_sha256"],
        sensor_xywh=[x, y, w, h],
        display_ev=case["display_ev"],
        noise=case["noise"],
        comparison="Same RAW, blur treatment, noise and model. Only CA prior availability changes. Profiles use the public camera-linear uint16 TIFF exports.",
        jpeg_sha256=sha(jpeg),
        output_sha256=sha(out),
        bindings=sources,
        rows=summaries,
    )
    (args.output / "plaque-prior-ablation.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
