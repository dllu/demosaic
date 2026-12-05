"""Check false blind CA on independent photographs with zero simulated lens displacement."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.unified_inference import load_unified
from fixed_qualitative import sha


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=96)
    args = p.parse_args()
    config = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(config["manifest"])
    assert sha(manifest) == config["manifest_sha256"]
    source = [r for r in map(json.loads, manifest.read_text().splitlines()) if r["split"] == "val"]
    model, binding, _ = load_unified(args.checkpoint, sha(args.checkpoint))
    rng = np.random.default_rng(1095234)
    rows = []
    interior = (..., slice(12, -12), slice(12, -12))

    def psnr(v, target):
        return float(-10 * (v - target)[interior].square().mean().clamp_min(1e-16).log10())

    for i, index in enumerate(rng.choice(len(source), args.count, replace=False)):
        row = source[index]
        image = np.load(manifest.parent / row["cache"], mmap_mode="r")
        side = min(244, *image.shape[:2])
        size = min(96, ((side - 44) // 2) // 8 * 8)
        y, x = [int(rng.integers(length - side + 1)) for length in image.shape[:2]]
        canvas = torch.from_numpy(image[y : y + side, x : x + side].copy()).cuda()[None]
        seed = 524209 + i
        metadata = {}
        raw, zero, colors, wb, shot, read, target = observe(
            canvas,
            torch.Generator(device="cuda").manual_seed(seed),
            size,
            ideal_lens=True,
            metadata=metadata,
            target_headroom=True,
            exposure_stops=(-2, 1),
        )
        assert zero.count_nonzero() == 0
        model.set_noise(shot, read)
        physical = {}
        if getattr(model, "sensor_frame_geometry", False):
            from demosaic.frame_geometry import sensor_frame

            physical["sensor_frame"] = sensor_frame(
                metadata["origin_xy"], metadata["sensor_hw"], device=raw.device
            )
            physical["matrix"] = metadata["camera_inverse"].inverse()
            physical["saturation_cutoff"] = (
                1 - 0.5 / (metadata["adc_levels"] * (1 - metadata["black"]))
            ).reshape(-1, 1, 1, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            blind, aux = model(pack(raw[:, None]), None, colors, wb, return_aux=True, **physical)
            informed = model(pack(raw[:, None]), None, colors, wb, lens_offsets=zero, **physical)
        gain = wb[:, :, None, None]
        rgb = target * gain
        opponent = rgb[:, (0, 2)] - rgb[:, 1:2]

        average = F.avg_pool2d(opponent, 3, 1, 1, count_include_pad=False)
        chroma = (opponent - average).abs().mean(1)[interior]
        selection = (chroma > torch.quantile(chroma, 0.80)) & (chroma > 0.001)
        flow = aux["field"].reshape(1, 2, 2, size, size).norm(dim=2)[interior][0]

        rows.append(
            dict(
                source_id=row["id"],
                seed=seed,
                source_xywh=[x, y, side, side],
                shot=float(shot),
                read=float(read),
                false_displacement_rb=flow.mean((-1, -2)).tolist(),
                chromatic_edge_sites=int(selection.sum()),
                chromatic_edge_displacement_sum=flow[:, selection[0]].sum(-1).tolist(),
                blind_psnr=psnr(blind, target),
                zero_prior_psnr=psnr(informed, target),
            )
        )
    count = sum(r["chromatic_edge_sites"] for r in rows)
    summary = dict(
        false_displacement_rb=np.mean([r["false_displacement_rb"] for r in rows], axis=0).tolist(),
        chromatic_edge_sites=count,
        chromatic_edge_false_rb=(
            np.sum([r["chromatic_edge_displacement_sum"] for r in rows], axis=0) / count
        ).tolist(),
        blind_psnr=np.mean([r["blind_psnr"] for r in rows]),
        zero_prior_psnr=np.mean([r["zero_prior_psnr"] for r in rows]),
    )
    args.output.write_text(
        json.dumps(
            dict(
                checkpoint=binding,
                manifest=sha(manifest),
                evaluator=sha(Path(__file__)),
                count=len(rows),
                target="Zero CA and zero PSF blur, finite photosite integration, independent rendered colors",
                summary=summary,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
