"""Replay saved three-camera linear predictions at the original display multipliers."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from build_unified_gallery import make_board, read_panel
from fixed_qualitative import (
    ROOT,
    bayer_crop,
    checked,
    display,
    load_json,
    native_crop,
    sha,
    write_json,
)

from demosaic.io import read_raw


def replay(receipt, crops, output):
    run = load_json(receipt)
    original = read_panel(receipt.with_suffix(".png"), run["png_sha256"])
    selection = checked(ROOT / "configs/real-camera-qualitative.json", run["selection_sha256"])
    result = {
        "prediction_receipt_sha256": sha(receipt),
        "selection_sha256": sha(selection),
        "display_ev": {},
    }
    rows = []
    for scene in load_json(selection):
        name = scene["id"]
        case = run["cases"][name]
        if scene["source_sha256"] != case["source_sha256"]:
            raise ValueError("Different exposure")
        raw, meta = read_raw(checked(ROOT / scene["source"], case["source_sha256"]))
        ev = math.log2(scene["display_exposure"])
        result["display_ev"][name] = ev
        for region, record in case["crops"].items():
            roi = record["sensor_xywh"]
            w, h = roi[2:]
            images = {"Noisy Malvar": bayer_crop(raw, roi, meta.white_balance, meta.pattern)}
            for i, (label, digest) in enumerate(record["native_rgb_f32_sha256"].items(), start=1):
                data = np.load(crops / name / region / f"{i}.npy")
                if hashlib.sha256(data.tobytes()).hexdigest() != digest:
                    raise ValueError(f"Unexpected linear crop for {name}/{region}/{label}")
                images[label] = torch.from_numpy(data)
            panels = {}
            for i, (label, rgb) in enumerate(images.items()):
                # Check the original EV board before applying the original multiplier convention.
                box = [8 + i * (w + 8), 43 + len(rows) * (h + 48), w, h]
                prior = display(rgb, meta.white_balance, meta.camera_to_srgb, case["display_ev"])
                if native_crop(original, box).tobytes() != prior.tobytes():
                    raise ValueError(f"Display registration changed for {name}/{region}/{label}")
                panels[label] = display(rgb, meta.white_balance, meta.camera_to_srgb, ev)
            title = (
                f"{scene['camera']}    /    {region}    ·    ISO {scene['iso']}    ·    {ev:+g} EV"
            )
            rows.append((f"{name}/{region}", title, [0, 0, w, h], panels))
    result["board"] = make_board(output.with_suffix(".png"), rows)
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("crops", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.resolve() == args.receipt.resolve():
        parser.error("Choose a separate JSON output for the display comparison")
    replay(args.receipt, args.crops, args.output)
