"""Supervise the existing Bayer lens encoder with two physical acquisitions of each training scene."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from demosaic.ca_optics import optical_blur
from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.unified_gat import UnifiedGAT, signed_gat
from fixed_qualitative import sha
from unified_training_data import PROFILES, Sources
from unified_training_optics import training_lens


@torch.no_grad()
def lens_pairs(scene, size, gen, profile, achromatic_probability):
    """Independent optical fields on a shared latent RGB image, CFA, PSF and exposure."""
    n, device = len(scene), scene.device

    def draw(*shape):
        return torch.rand(n, *shape, generator=gen, device=device)

    rgb = scene.permute(0, 3, 1, 2).float() / 65535
    rgb = F.interpolate(rgb, (2 * size, 2 * size), mode="bilinear", align_corners=False)
    luma = rgb.mean(1, keepdim=True)
    chroma = torch.where(draw(1, 1, 1) < achromatic_probability, 0.08 * draw(1, 1, 1), 1.0)
    # Change color independently of lens orientation and preserve truly chromatic edges.
    rgb = luma + chroma * (rgb - luma)
    gains = 2 ** (-0.65 + 1.6 * draw(3, 1, 1))
    level = 2 ** (-1.3 + 2.2 * draw(1, 1, 1))
    img = rgb * gains * level
    sigma = (0.05 + 1.4 * draw(1)) * (0.75 + 0.5 * draw(3))
    img = optical_blur(img, sigma)
    colors = torch.stack([color_indices(p, device=device) for p in PATTERNS])[
        torch.randint(4, (n,), device=device, generator=gen)
    ]
    shot, read = profile
    raw, correct, supplied = [], [], []
    for _ in range(2):
        warp, prior, _, truth = training_lens(n, size, gen, device=device, return_truth=True)
        sites = mosaic(F.avg_pool2d(warp(img), 2), colors).clamp_min(0)
        noisy = torch.poisson(sites / shot, generator=gen) * shot if shot else sites
        noise = torch.randn(sites.shape, device=device, generator=gen) * math.sqrt(read)
        raw.append(((noisy + noise).clamp(-0.025, 1) * 65535).round() / 65535)
        correct.append(truth)
        supplied.append(prior)
    return (
        torch.cat(raw),
        colors.repeat(2, 1),
        torch.cat(correct),
        torch.cat(supplied),
        sigma.repeat(2, 1),
    )


def pair_loss(lens, scene, size, gen, profile, achromatic_probability=0.35):
    raw, colors, truth, supplied, sigma = lens_pairs(
        scene, size, gen, profile, achromatic_probability
    )
    shot, read = profile
    variance = read + 0.375 * shot**2
    noise = ((shot + variance) ** 0.5 + variance**0.5) / 2 if shot else read**0.5
    z = signed_gat(raw, shot, read)
    n = len(scene)
    valid = (
        (torch.rand(n, 1, 1, 1, device=raw.device, generator=gen) < 0.20).float().repeat(2, 1, 1, 1)
    )
    with torch.autocast(raw.device.type, dtype=torch.bfloat16, enabled=raw.is_cuda):
        field, blur = lens(z, colors, supplied * valid, valid, noise)
    # High-gradient areas disclose motion. Flat neighborhoods do not independently identify it.
    green = (raw * (colors == 1)[:, :, None, None]).sum(1, keepdim=True) * 0.5
    fine = (green - F.avg_pool2d(green, 5, 1, 2, count_include_pad=False)).abs()
    evidence = F.avg_pool2d(fine, 9, 1, 4, count_include_pad=False)
    evidence = F.interpolate(evidence, size=field.shape[-2:], mode="bilinear", align_corners=False)
    evidence = (0.12 + 0.88 * evidence / (evidence + 0.006 + math.sqrt(shot) * 0.12)).detach()
    cut = (..., slice(16, -16), slice(16, -16))
    error = (field - truth)[cut]
    weight = evidence[cut]
    first, second = error.chunk(2)
    pair_weight = torch.minimum(*weight.chunk(2))

    def robust(v, w):
        return (
            F.smooth_l1_loss(v, torch.zeros_like(v), reduction="none", beta=0.25) * w
        ).mean() / w.mean()

    bias = (error * weight).sum((-2, -1)) / weight.sum((-2, -1)).clamp_min(1e-6)
    blur_loss = F.smooth_l1_loss(blur[cut].mean((-2, -1)), sigma, beta=0.12)
    return (
        robust(error, weight)
        + 0.75 * robust(second - first, pair_weight)
        + 0.65 * bias.abs().mean()
        + 0.30 * blur_loss
    )


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(531127)
    model = UnifiedGAT()
    model.load_state_dict(load_file(args.parent))
    lens = model.lens.cuda().to(memory_format=torch.channels_last)
    del model
    ema = copy.deepcopy(lens).eval().requires_grad_(False)
    opt = torch.optim.AdamW(lens.parameters(), fused=True, lr=0.00045)
    dirs = [
        Path(".cache/unified-gat-v1/compact-bank0"),
        Path(".cache/unified-gat-v1/compact-bank2"),
    ]
    sources = Sources(dirs, None, compact=True)
    statefile = args.out / "resume.pt"
    parent_hash = sha(args.parent)
    start, elapsed = 0, 0.0
    if statefile.exists():
        state = torch.load(statefile, map_location="cpu", weights_only=True)
        assert state["parent"] == parent_hash and state["recipe"] == sha(Path(__file__))
        lens.load_state_dict(state["raw"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        start, elapsed = state["step"], state["seconds"]
    tick = time.monotonic()
    for i in range(start, args.steps):
        rng = np.random.default_rng(392151 + i)
        gen = torch.Generator(device="cuda").manual_seed(890751 + i)
        # Begin with clear registered edges, then cover sensor-noise and surface colors.
        phase = min(1, i / 1000)
        profile = PROFILES[int(rng.integers(0, 4 if i < 400 else len(PROFILES)))]
        scene = sources.batch(i, args.batch, rng)
        loss = pair_loss(
            lens, scene, int(rng.choice([96, 128, 160, 192])), gen, profile, 0.80 - 0.45 * phase
        )
        opt.param_groups[0]["lr"] = 0.00045 * (
            0.18 + 0.82 * (1 + math.cos(math.pi * i / args.steps)) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lens.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(lens.parameters()), 0.012)
        step = i + 1
        if step == 1 or step % 200 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        loss=float(loss.detach()),
                        seconds=elapsed + time.monotonic() - tick,
                    )
                ),
                flush=True,
            )
        if step % 500 == 0 or step == args.steps:
            rec = dict(
                step=step,
                seconds=elapsed + time.monotonic() - tick,
                parent=parent_hash,
                recipe=sha(Path(__file__)),
                examples=2 * step * args.batch,
                weights="EMA",
                trainable=sum(p.numel() for p in lens.parameters()),
                banks=[sha(f / "bank.json") for f in dirs],
            )
            torch.save(
                dict(
                    **rec, raw=lens.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict()
                ),
                args.out / "resume.tmp",
            )
            os.replace(args.out / "resume.tmp", statefile)
            if step in (500, args.steps):
                dst = args.out / f"lens-{step:06}.safetensors"
                save_file(
                    {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
                    dst,
                    metadata={
                        "parent": parent_hash,
                        "step": str(step),
                        "weights": "EMA",
                        "component": "UnifiedGAT.lens",
                    },
                )
                (args.out / f"lens-{step:06}.json").write_text(
                    json.dumps(dict(**rec, checkpoint_sha256=sha(dst)), indent=2) + "\n"
                )


if __name__ == "__main__":
    main()
