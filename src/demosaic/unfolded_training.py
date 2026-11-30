"""Training-only sensor augmentation and detail supervision for the packed model."""

import math

import torch
from torch.nn import functional as F

from .cfa import PATTERNS, mosaic
from .color import render
from .noise import variance_map


def chromatic_aberration(rgb, amount):
    h, w = rgb.shape[-2:]
    grid = F.affine_grid(
        torch.eye(2, 3, device=rgb.device)[None], (1, 1, h, w), align_corners=False
    )
    scales = rgb.new_tensor([1 + amount / w, 1.0, 1 - amount / w]).view(3, 1, 1, 1)
    grid = (grid * scales).repeat(len(rgb), 1, 1, 1)
    return F.grid_sample(
        rgb.reshape(-1, 1, h, w), grid, align_corners=False, padding_mode="border"
    ).reshape_as(rgb)


def configured_dark_shape(binding):
    if binding is None:
        return None
    import json

    from .dark_frames import noise_shape
    from .experiments.artifacts import checked

    return noise_shape(json.loads(checked(binding).read_text()))


def sensor_stress(batch, profile=None):
    """Replace read noise before clipping and ADC, optionally using a measured dark-noise shape."""
    clean = mosaic(batch["sensor_target"], batch["colors"]).clamp_min(0)
    shot, read = batch["shot"], batch["read"]
    signal = torch.where(shot > 0, torch.poisson(clean / shot.clamp_min(1e-12)) * shot, clean)
    u = torch.rand_like(clean).clamp(1e-6, 1 - 1e-6)
    if profile is None:
        lam = -0.15
        beta = math.gamma(1 + lam) ** 2 / math.gamma(2 + 2 * lam)
        std = math.sqrt((2 / (1 + 2 * lam) - 2 * beta) / lam**2)
        pixel = (u.pow(lam) - (1 - u).pow(lam)) / (lam * std)
        row_mix, pixel_mix = 0.05**0.5, 0.95**0.5
    else:
        # Reflect the calibrated phase ordering to each training example's Bayer layout.
        red = (batch["colors"] == 0).int().argmax(1)
        order = torch.arange(4, device=u.device)[None] ^ (
            red[:, None] ^ PATTERNS[profile["cfa"]].index(0)
        )

        def aligned(values):
            return u.new_tensor(values)[order][..., None, None]

        lam = aligned(profile["lambda"]).double()
        logistic = lam.abs() < 1e-3
        safe = torch.where(logistic, -0.15, lam)
        beta = (2 * torch.lgamma(1 + safe) - torch.lgamma(2 + 2 * safe)).exp()
        std = ((2 / (1 + 2 * safe) - 2 * beta) / safe.square()).sqrt()
        pixel = torch.where(
            logistic,
            torch.logit(u.double()) * (math.sqrt(3) / math.pi),
            (u.double().pow(safe) - (1 - u.double()).pow(safe)) / (safe * std),
        ).float()
        fraction = aligned(profile["row_fraction"])
        row_mix, pixel_mix = fraction.sqrt(), (1 - fraction).sqrt()
        read = read * aligned(profile["read_gain"])
    b, _, h, _ = clean.shape
    row = torch.randn(b, 2, h, 1, device=clean.device).repeat_interleave(2, dim=1)
    hot = (torch.rand_like(clean) < 1e-5) * 0.025
    signal = signal + read.sqrt() * (pixel_mix * pixel + row_mix * row) + hot
    black = batch["adc_black_level"]
    raw = (((signal * (1 - black) + black).clamp(0, 1) * 65535).round() / 65535 - black) / (
        1 - black
    )
    batch.update(packed=raw, variance=variance_map(raw, shot, read))


def fidelity_loss(pred, batch):
    target = batch["target"]
    display, truth = [render(x, batch["wb"], batch["matrix"]) for x in (pred, target)]
    residual = display - truth
    linear = (pred - target).abs().mean()
    sd = (batch["variance"] + 1e-6).sqrt()
    sensor_error = mosaic(pred - batch["sensor_target"], batch["colors"])
    valid = mosaic(batch["sensor_target"], batch["colors"]) < 0.98
    sensor = (sensor_error.abs() / sd).clamp_max(20).masked_fill(~valid, 0).mean()

    def stops(rgb):
        luminance = (rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1)
        return torch.log2(1 + 128 * luminance.clamp_min(0))

    stop_error = (stops(pred) - stops(target)).abs().mean()
    # Signed diagonal bands and local focal Fourier error retain phase. No magnitude matching.
    diagonal = (residual[..., 1:, 1:] - residual[..., :-1, :-1]).abs().mean() + (
        residual[..., 1:, :-1] - residual[..., :-1, 1:]
    ).abs().mean()
    patches = F.pixel_unshuffle(residual, 8).reshape(
        len(pred), 3, 8, 8, pred.shape[-2] // 8, pred.shape[-1] // 8
    )
    mag = torch.fft.rfft2(patches, dim=(2, 3), norm="ortho").abs()
    focal = (mag * (mag.detach() / mag.detach().amax((2, 3), keepdim=True).clamp_min(1e-6))).mean()
    valid_chroma = (batch["sensor_target"] < 0.98) & (target > 0.01)
    highlights = batch["sensor_target"].amax(1, keepdim=True) >= 0.98
    chroma = pred.clamp_min(0.01).log() - target.clamp_min(0.01).log()
    pair = valid_chroma & valid_chroma.roll(1, 1) & highlights
    chroma_loss = ((chroma - chroma.roll(1, 1)).abs() * pair).sum() / pair.sum().clamp_min(1)
    return (
        linear
        + (residual.square() + 1e-8).sqrt().mean()
        + 0.03 * stop_error
        + 0.003 * sensor
        + 0.08 * diagonal
        + 0.15 * focal
        + 0.01 * chroma_loss
    )
