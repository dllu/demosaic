"""Separate coherent detector response from stochastic transfer at fixed restoration weights."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.unified_gat import signed_gat
from demosaic.unified_inference import load_unified
from fixed_qualitative import sha


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--draws", type=int, default=48)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    digest = sha(a.checkpoint)
    net = load_unified(a.checkpoint, digest, a.device)[0]
    modes = ["trained", "legacy-gain"] if getattr(net, "detector_prox", None) else ["trained"]
    device = torch.device(a.device)
    side = 256
    y, x = torch.meshgrid(
        *(torch.arange(side, device=device).float() for _ in range(2)), indexing="ij"
    )
    rows = []
    for i in range(a.draws):
        seed = 512314 + i
        gen = torch.Generator(device=device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        phase_name = tuple(PATTERNS)[i % 4]
        colors = color_indices(phase_name, device=device)[None]
        level = 2 ** rng.uniform(-8.5, -3)
        base = x.new_tensor([0.8, 1, 0.73])[None, :, None, None] * level
        shot, read = [(0.00016, 8e-8), (0.0012, 3.2e-6), (0.0035, 1.9e-5)][i % 3]
        net.set_noise(shot, read)
        # Rotate profile/noise pairing across seed blocks.
        pattern = ("finite-grating", "edge", "opponent-grating")[(i + i // 3) % 3]
        theta = rng.uniform(0, np.pi)
        u = (x - 128) * np.cos(theta) + (y - 128) * np.sin(theta)
        v = -(x - 128) * np.sin(theta) + (y - 128) * np.cos(theta)
        window = (v.abs() < 57) & (u.abs() < 68)
        pitch = rng.uniform(5, 17)
        carrier = torch.sin(2 * torch.pi * u / pitch + rng.uniform(-np.pi, np.pi))
        spatial = (u / 1.2).tanh() if pattern == "edge" else carrier
        chroma = x.new_tensor([-1, 1, -1] if pattern == "opponent-grating" else [1, 1, 1])
        modulation = base * chroma[None, :, None, None] * 0.25 * (spatial * window)
        mean0 = mosaic(base.expand(1, 3, side, side), colors)
        mean1 = mosaic(base + modulation, colors)
        low = torch.minimum(mean0, mean1)
        photons = torch.poisson(low / shot, generator=gen) * shot
        increments = torch.poisson((mean1 - mean0).abs() / shot, generator=gen) * shot
        shared = photons + torch.randn(low.shape, device=device, generator=gen) * np.sqrt(read)
        base_raw = shared + torch.where(mean0 > mean1, increments, 0)
        changed = shared + torch.where(mean1 > mean0, increments, 0)
        independent = torch.poisson(mean0 / shot, generator=gen) * shot + torch.randn(
            low.shape, device=device, generator=gen
        ) * np.sqrt(read)
        inside = (v.abs() < 46) & (u.abs() < 56)
        outside = (v.abs() > 65) & (v.abs() < 85) & (u.abs() < 56)
        targets = modulation[0, :, inside]
        denominator = targets.square().mean(-1).clamp_min(1e-15)
        context = {"blur_sigma": x.new_zeros(1, 3), "frame_coefficients": x.new_zeros(1, 2, 4)}
        fixed = net.detector_update
        for mode in modes:
            switch = (
                patch.object(net, "detector_prox", None) if mode == "legacy-gain" else nullcontext()
            )
            captured = {}

            def capture(proposal, confidence, packed, color, grid, flow, blur, cutoff, span, s, r):
                def output(raw):
                    z = fixed(
                        proposal, confidence, raw, color, grid, flow, blur, cutoff, span, s, r
                    )
                    return z, signed_gat(z, s, r, inverse=True)

                z, parent = output(packed)
                delta = output(changed)[1] - parent
                noise = output(independent)[1] - parent
                captured["innovation_signed_gain"] = (
                    (delta[0, :, inside] * targets).mean(-1) / denominator
                ).tolist()
                captured["innovation_noise_dn16"] = (
                    noise[0, :, inside].square().mean(-1).sqrt() * 65535 / np.sqrt(2)
                ).tolist()
                return z

            with switch:
                with patch.object(net, "detector_update", capture):
                    original = net(base_raw, None, colors, **context)
                response = net(changed, None, colors, **context) - original
            rows.append(
                {
                    "seed": seed,
                    "phase": phase_name,
                    "pattern": pattern,
                    "mode": mode,
                    "pitch": pitch,
                    "shot": shot,
                    "read": read,
                    "level": level,
                    **captured,
                    "whole_signed_gain": (
                        (response[0, :, inside] * targets).mean(-1) / denominator
                    ).tolist(),
                    "whole_exterior_fraction": (
                        response[0, :, outside].square().mean(-1) / denominator
                    )
                    .sqrt()
                    .tolist(),
                }
            )
    summary = {}
    for pattern in ("finite-grating", "edge", "opponent-grating"):
        summary[pattern] = {}
        for mode in modes:
            subset = [r for r in rows if (r["pattern"], r["mode"]) == (pattern, mode)]
            summary[pattern][mode] = {
                k: np.mean([r[k] for r in subset], axis=0).tolist()
                for k in (
                    "innovation_signed_gain",
                    "innovation_noise_dn16",
                    "whole_signed_gain",
                    "whole_exterior_fraction",
                )
            }
    a.output.write_text(
        json.dumps(
            {
                "checkpoint": digest,
                "program": sha(Path(__file__)),
                "source": {
                    f: sha(Path("src/demosaic") / f)
                    for f in (
                        "unified_naf.py",
                        "detector_prox.py",
                        "sensor_optics.py",
                        "native_spectrum.py",
                    )
                },
                "draws": a.draws,
                "device": a.device,
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
