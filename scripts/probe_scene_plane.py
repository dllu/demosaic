"""Replay the smooth-field factorial with full-scene Bayer plane fitting."""

from pathlib import Path

import probe_smooth_raw as pilot
import torch

from demosaic.mesh_carrier_fit import refine_raw_mesh_carriers
from demosaic.scene_plane import refine_smooth_region

original_evaluate = pilot.evaluate


def evaluate(model, raw, roi, colors, wb, matrix, shot, read):
    # Compute the same parent and carrier-only controls as the short-scale study.
    outs, noisy, _ = original_evaluate(model, raw, roi, colors, wb, matrix, shot, read)
    base = outs["parent"].numpy()
    smooth, counts = refine_smooth_region(
        base, raw.numpy(), colors.tolist(), roi, shot=shot, read=read, sizes=(128, 256, 512, 1024)
    )
    both = refine_raw_mesh_carriers(
        smooth,
        raw.numpy(),
        colors.tolist(),
        roi,
        shot=shot,
        read=read,
        white_balance=wb.numpy(),
        camera_to_srgb=matrix.numpy(),
    )
    outs.update(smooth=torch.from_numpy(smooth), composed=torch.from_numpy(both))
    return outs, noisy, counts


if __name__ == "__main__":
    pilot.OUT = Path("docs/results/scene-plane-mesh-v1")
    pilot.IMAGES = Path("docs/images/scene-plane-mesh-v1")
    pilot.evaluate = evaluate
    pilot.main()
