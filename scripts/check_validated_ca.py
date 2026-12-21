"""Measure radial calibration error on the 80 registered validation photos, CPU noise draw."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import checked, load_json, sha, write_json
from torch.nn import functional as F

from demosaic import radial_registration
from demosaic.ca_optics import optical_blur
from demosaic.cfa import color_indices, mosaic, unpack
from demosaic.data import camera_pair
from demosaic.lateral_ca import RadialCA

PANEL = Path("docs/results/unified-radial-registration/synthetic-fields.json")
SIDE = 448
RADIUS = SIDE / np.sqrt(2)
AXIS = np.linspace(0, 1, 33)


def field(coeff):
    return RadialCA(tuple(AXIS), *(tuple((a + b * AXIS**2) / RADIUS) for a, b in coeff))


def simulate(source, case, exposure):
    x, y, w, h = case["xywh"]
    data = np.load(checked(source, case["source"]), mmap_mode="r")
    rgb = (
        torch.tensor(data[y : y + h, x : x + w], dtype=torch.float32).permute(2, 0, 1)[None] / 65535
    )
    wb = torch.tensor([[1.65, 1, 1.31]])
    inverse = torch.tensor([[[0.81, 0.13, 0.06], [0.12, 0.82, 0.06], [0.03, 0.14, 0.83]]])
    camera, _ = camera_pair(rgb * 2**exposure, inverse, wb, reconstruct_highlights=True)
    blurred = optical_blur(camera, torch.tensor([case["sigma"]]))
    truth = field(case["coeff"])
    # Warp at twice sensor resolution, then integrate each detector and sample its color.
    yy, xx = (np.indices((h, w)) + 0.5) / 2 - 0.5
    grids = []
    for channel in range(3):
        dx, dy = truth.offset(xx, yy, (SIDE, SIDE), channel, inverse=True)
        grids.append(np.stack((xx + dx + 0.5, yy + dy + 0.5), -1) * 2 / SIDE - 1)
    warped = F.grid_sample(
        blurred.reshape(3, 1, h, w),
        torch.tensor(np.stack(grids), dtype=torch.float32),
        align_corners=False,
        padding_mode="border",
    )
    phases = color_indices(case["pattern"])[None]
    signal = mosaic(F.avg_pool2d(warped.view_as(camera), 2), phases).clamp_min(0)
    shot, read = case["noise"]
    g = torch.Generator().manual_seed(case["seed"])
    noisy = (
        torch.poisson(signal / shot, generator=g) * shot
        + torch.randn(signal.shape, generator=g) * read**0.5
    )
    return unpack((noisy.clamp(-0.02, 1) * 16383).round() / 16383)[0, 0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panel = load_json(PANEL)
    manifest = checked(
        Path(load_json(Path("configs/ca-corpus.json"))["manifest"]), panel["manifest"]
    )
    bank = [
        s
        for s in map(json.loads, manifest.read_text().splitlines())
        if s["split"] == "val" and min(s["shape"][:2]) >= 896
    ]
    # Recover the original exposure draw (not stored in the original receipt).
    exclude = np.random.default_rng(830187).choice(len(bank), 30, replace=False)
    rng = np.random.default_rng(176321)
    ids = rng.choice(np.setdiff1d(np.arange(len(bank)), exclude), 80, replace=False)
    rows = []
    for idx, case in zip(ids, panel["rows"], strict=True):
        source = bank[idx]
        h, w = source["shape"][:2]
        y, x = rng.integers(h - 895), rng.integers(w - 895)
        if case["id"] != source["id"] or case["xywh"] != [x, y, 896, 896]:
            raise ValueError("Photo source or crop changed")
        exposure = rng.uniform(-1, 1)
        np.testing.assert_allclose(rng.uniform(0.12, 1, 3), case["sigma"])
        rng.random(6)  # The receipt already provides both 2x2 coefficients and two scale errors.
        raw = simulate(manifest.parent / source["cache"], case, exposure)
        truth, prior = field(case["coeff"]), field(case["prior"])
        selected, fit = radial_registration.refine_radial(
            raw, case["pattern"], prior, *case["noise"], device="cpu", validate=True
        )
        unconstrained, _ = radial_registration.refine_radial(
            raw, case["pattern"], prior, *case["noise"], device="cpu"
        )
        scores = {}
        for channel in ("red", "blue"):

            def error(f, channel=channel, truth=truth):
                delta = np.interp(AXIS, f.radii, getattr(f, channel)) - getattr(truth, channel)
                return float(np.sqrt(np.mean((delta * AXIS * RADIUS) ** 2)))

            scores[channel] = {
                "prior": error(prior),
                "validated": error(selected),
                "refined": error(unconstrained),
            }
        rows.append(
            {
                "id": case["id"],
                "regime": case["regime"],
                "exposure_ev": exposure,
                "radial_rms_px": scores,
                "validation": fit["spatial_validation"],
            }
        )
        print(len(rows), case["regime"], scores, flush=True)
    write_json(
        args.output,
        {
            "panel_sha256": sha(PANEL),
            "program_sha256": sha(Path(__file__)),
            "registration_sha256": sha(Path(radial_registration.__file__)),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
