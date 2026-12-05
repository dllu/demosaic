"""Separate cross-spectrum color rectification and forward-residual noise from the learned proposal."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.native_spectrum import spectral_bands
from demosaic.sensor_optics import DetectorGrid
from demosaic.unified_frame import FrameUnifiedGAT
from demosaic.unified_gat import signed_gat
from demosaic.unified_inference import load_unified
from demosaic.unified_naf import detector_blur
from fixed_qualitative import sha


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--draws", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = args.device
    model = (
        None
        if args.checkpoint is None
        else load_unified(args.checkpoint, sha(args.checkpoint), device)[0]
    )
    side = 256
    y, x = torch.meshgrid(*(torch.arange(side, device=device),) * 2, indexing="ij")
    wave = torch.cos((x * 17 + y * 11) * (2 * torch.pi / side))
    rows = defaultdict(list)
    for i in range(args.draws):
        seed = 1620523 + i
        gen = torch.Generator(device=device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        colors = color_indices(list(PATTERNS)[i % 4], device=device)[None]
        level = 2 ** rng.uniform(-8, -2)
        shot, read = [(0.00016, 8e-8), (0.0012, 3.2e-6), (0.0035, 1.9e-5)][i % 3]
        shot, read = (torch.full((1, 1, 1, 1), v, device=device) for v in (shot, read))
        noise = FrameUnifiedGAT.noise_scale(shot, read)
        base = torch.tensor([0.8, 1, 0.7], device=device)[None, :, None, None] * level
        for scene in ("uniform", "parallel", "opponent"):
            amplitude = base * 0.42
            if scene == "opponent":
                amplitude = amplitude * base.new_tensor([-1, 1, -1])[None, :, None, None]
            rgb = base + amplitude * wave * (scene != "uniform")
            sig = mosaic(rgb, colors)
            raw = (
                torch.poisson(sig / shot, generator=gen) * shot
                + torch.randn(sig.shape, device=device, generator=gen) * read.sqrt()
            )
            z = signed_gat(raw, shot, read)
            truth = signed_gat(rgb, shot, read)
            sl = (..., slice(48, -48), slice(48, -48))
            ref = truth[sl] - truth[sl].mean((-2, -1), keepdim=True)
            clipped = raw >= 1 - 0.5 / 65535
            for window in (16, 64):
                for gate in ("two-sided", "positive", "green-consensus"):
                    band = spectral_bands(z, colors, clipped, noise, window, gate)[sl]
                    rms = band.square().mean((-2, -1)).sqrt() / noise.flatten()[0]
                    response = (band * ref).sum((-2, -1)) / ref.square().sum((-2, -1)).clamp_min(
                        1e-12
                    )
                    rows["spectrum"].append(
                        dict(
                            seed=seed,
                            scene=scene,
                            window=window,
                            gate=gate,
                            rms_in_noise_units=rms[0].tolist(),
                            transfer=response[0].tolist() if scene != "uniform" else None,
                        )
                    )
            if scene != "uniform" or model is None:
                continue
            # Keep proposal, optical context, confidence and noise fixed. Change only the
            # detector samples used to compute r. This excludes the upstream anchor.
            captured = {}
            original = model.detector_update

            def tap(
                proposal, confidence, packed, colors, grid, flow, sigma, cutoff, span, shot, read
            ):
                second = (
                    torch.poisson(sig / shot, generator=gen) * shot
                    + torch.randn(sig.shape, device=device, generator=gen) * read.sqrt()
                )
                delta = packed - second
                out = original(
                    proposal,
                    confidence,
                    packed,
                    colors,
                    grid,
                    flow,
                    sigma,
                    cutoff,
                    span,
                    shot,
                    read,
                )
                other = original(
                    proposal,
                    confidence,
                    second,
                    colors,
                    grid,
                    flow,
                    sigma,
                    cutoff,
                    span,
                    shot,
                    read,
                )
                diff = signed_gat(out, shot, read, inverse=True) - signed_gat(
                    other, shot, read, inverse=True
                )
                det = grid.project(detector_blur(diff, sigma))
                u, v = delta[..., 24:-24, 24:-24], det[..., 24:-24, 24:-24]
                captured.update(
                    seed=seed,
                    phase_transfer=((u * v).mean((-2, -1)) / u.square().mean((-2, -1)))
                    .flatten()
                    .tolist(),
                    rgb_noise_dn16=(diff[sl].square().mean((-2, -1)).sqrt() * 65535 / 2**0.5)
                    .flatten()
                    .tolist(),
                )
                return out

            model.detector_update = tap
            model.set_noise(shot, read)
            try:
                model(
                    raw,
                    None,
                    colors,
                    blur_sigma=torch.zeros(1, 3, device=device),
                    frame_coefficients=torch.zeros(1, 2, 4, device=device),
                )
            finally:
                del model.detector_update
            rows["detector"].append(captured)
    summary = {}
    for scene in ("uniform", "parallel", "opponent"):
        summary[scene] = {}
        for w in (16, 64):
            summary[scene][w] = {}
            for g in ("two-sided", "positive", "green-consensus"):
                select = [
                    r
                    for r in rows["spectrum"]
                    if (r["scene"], r["window"], r["gate"]) == (scene, w, g)
                ]
                key = "rms_in_noise_units" if scene == "uniform" else "transfer"
                summary[scene][w][g] = np.mean([r[key] for r in select], axis=0).tolist()
    if rows["detector"]:
        summary["detector_paired_mean_gain"] = float(
            np.mean([r["phase_transfer"] for r in rows["detector"]])
        )
        summary["detector_single_draw_rgb_noise_dn16"] = np.mean(
            [r["rgb_noise_dn16"] for r in rows["detector"]], axis=0
        ).tolist()
    result = dict(
        summary=summary,
        rows=rows,
        draws=args.draws,
        checkpoint=sha(args.checkpoint) if model is not None else None,
        program=sha(Path(__file__)),
        sensor_source=sha(Path("src/demosaic/unified_naf.py")),
        spectrum_source=sha(Path("src/demosaic/native_spectrum.py")),
        scope="Independent detector noise on 256px fields. Signed-wave transfer at (17,11) cycles/frame in central 160px. Detector pair holds the first proposal fixed.",
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
