"""Shift a 384 px input by 32 px along each axis and compare the same sensor sites."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from audit_spectral_leakage import observation
from overlap import set_overlap
from probe import ARMS, ROOT, SOURCE, digest, ieee_fp32, load_unified

from demosaic.cfa import pack


@torch.inference_mode()
def main():
    ck = ROOT / "nafnet-envelope/nafnet-envelope-012000.safetensors"
    result = {
        "checkpoint": json.loads(SOURCE.read_text())["checkpoint_sha256"],
        "scripts": {
            name: digest(Path(__file__).with_name(name))
            for name in ("shift.py", "probe.py", "overlap.py")
        },
        "rows": [],
    }
    output = Path(sys.argv[1])
    for arm, widths in (
        ("control", [128] * 5),
        ("fine", ARMS["fine"]),
        ("deep", ARMS["deep"]),
        ("window64", [64] * 5),
        ("overlap64", 64),
        ("overlap96", 96),
    ):
        model, _, _ = load_unified(ck, result["checkpoint"], device="cpu")
        if isinstance(widths, int):
            set_overlap(model, widths)
        else:
            model.set_pool_windows(widths)
        rms = []
        for seed in range(770220, 770232):
            data = observation(seed, size=416, coupled=True, junction=True)
            _, raw, _, _, _, _, colors, shot, read, kind = data
            x = pack(torch.from_numpy(np.stack((raw[:384, :384], raw[32:, 32:])))[:, None])
            model.set_noise(shot, read)
            y = model(
                x,
                x.clamp_min(0) * shot + read,
                colors[None].expand(2, -1),
                x.new_tensor([[1.6, 1, 1.85]]).expand(2, -1),
                torch.eye(3)[None].expand(2, -1, -1),
            )
            # Canvas 128:288 in both axes. Exclude the outer 96 px in both views.
            delta = (y[0, :, 128:288, 128:288] - y[1, :, 96:256, 96:256]) * 65535
            rms.append(float(delta.square().mean().sqrt()))
            result["rows"].append({"arm": arm, "seed": seed, "case": kind, "rms_dn16": rms[-1]})
        print(arm, np.mean(rms), flush=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        del model


if __name__ == "__main__":
    with ieee_fp32():
        main()
