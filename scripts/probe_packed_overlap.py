"""Measure tile overlap and a distant saturated patch on matching native camera samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from demosaic.cfa import color_indices, pack
from demosaic.experiments.artifacts import reference
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.io import read_raw
from demosaic.precision import ieee_fp32


def run(args):
    raw, meta = read_raw(args.input)
    x, y = 5200, 1000
    cut = raw[y : y + 1536, x : x + 1536].copy()
    colors = color_indices(meta.pattern)
    wb = torch.as_tensor(meta.white_balance, dtype=torch.float32)
    mat = torch.as_tensor(meta.camera_to_srgb, dtype=torch.float32)
    shot, read = 0.00128, 6.5536e-6
    results = []
    for path in args.checkpoints:
        model, state = load_checkpoint(path, "cuda")
        model.eval()
        binding = state["loaded_sha256"]
        del state
        estimates = {}
        stride = {}
        for overlap in (64, 32, 24, 16):
            image, stats = restore_tiled(
                model,
                cut,
                colors,
                tile=512,
                batch_size=1,
                overlap=overlap,
                device="cuda",
                precision="float16",
                wb=wb,
                matrix=mat,
                shot=shot,
                read=read,
            )
            estimates[overlap] = image.numpy()
            stride[overlap] = stats["tile_stride"]
        grid = []
        for overlap, im in estimates.items():
            diff = (im - estimates[64]) * 65535
            h, w = cut.shape
            # Include fixed uncovered final tile coordinates as in restore_tiled.
            seam = np.zeros((h, w), dtype=bool)
            for boundary in sorted(set(list(range(0, h - 512, stride[overlap])) + [h - 512]))[1:]:
                seam[boundary : boundary + 8] = True
                seam[:, boundary : boundary + 8] = True
            grid.append(
                {
                    "requested": overlap,
                    "stride": stride[overlap],
                    "rms_dn16": float(np.sqrt(np.mean(diff**2))),
                    "seam_rms_dn16": float(np.sqrt(np.mean(diff[:, seam] ** 2))),
                    "maximum_dn16": float(np.abs(diff).max()),
                }
            )

        # Restore the same top-left patch twice, changing only the far lower-right samples.
        def corner(modified, model=model):
            pixel = torch.from_numpy(cut[:512, :512].copy()).cuda()
            if modified:
                pixel[-32:, -32:] = 1.0
            packed = pack(pixel[None, None])
            model.set_noise(shot, read)
            with torch.autocast("cuda", torch.float16):
                return model(
                    packed,
                    packed.clamp_min(0) * shot + read,
                    colors.cuda()[None],
                    wb.cuda()[None],
                    mat.cuda()[None],
                )[..., :128, :128]

        delta = (corner(True) - corner(False)).abs() * 65535
        results.append(
            {
                "checkpoint_sha256": binding,
                "overlaps": grid,
                "distant_lamp_mae_dn16": float(delta.mean()),
                "distant_lamp_max_dn16": float(delta.max()),
            }
        )
    args.output.write_text(
        json.dumps(
            {
                "capture": reference(args.input),
                "roi": [x, y, 1536, 1536],
                "shot": shot,
                "read": read,
                "geometry": "FP16 eager, 512 tiles. Compare against 64 overlap on the same 1536px window. Lamp independently evaluated on one 512px tile. Includes semantic and normalization responses.",
                "rows": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    with torch.inference_mode(), ieee_fp32():
        run(p.parse_args())
