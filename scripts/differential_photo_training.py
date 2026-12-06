"""Paired interventions in photographed detail and electronic read noise."""

import torch
from torch.nn import functional as F

from coupled_sensor_training import coupled_observation
from demosaic.cfa import mosaic
from demosaic.unified_gat import signed_gat


def differential_exposures(batch, generator):
    """Two scene contrasts crossed with two electronic reads of the same photons."""
    if batch["domain"] != "photo" or batch["mask"] is not None:
        raise ValueError("Differential exposures require exact camera-linear photographic targets")
    truth = batch["target"].float()
    n, _, h, w = truth.shape

    def draw():
        return torch.rand(n, 1, 1, 1, device=truth.device, generator=generator)

    # Modulate photographed detail around a smooth, spatially varying background.
    # Fractional amplitudes preserve measured shading and the spectrum of the source.
    width = (3, 7, 15)[int(torch.randint(3, (), device=truth.device, generator=generator))]
    local = F.avg_pool2d(truth, width, 1, width // 2, count_include_pad=False)
    y = torch.linspace(-1, 1, h, device=truth.device).view(1, 1, h, 1)
    x = torch.linspace(-1, 1, w, device=truth.device).view(1, 1, 1, w)
    angle = 2 * torch.pi * draw()
    distance = x * angle.cos() + y * angle.sin() + draw() - 0.5
    window = (0.5 + distance * min(h, w) / (2 + 18 * draw())).clamp(0, 1)
    step = (0.15 + 0.65 * draw()) * window * (truth - local)
    step = step.sign() * torch.minimum(step.abs(), 0.85 * truth.clamp_min(0))
    scenes = torch.stack((truth - step, truth + step))
    colors = batch["colors"].repeat(2, 1)
    sites = mosaic(scenes.flatten(0, 1), colors)
    shot = batch["shot"].reshape(n).repeat(2)
    photons = coupled_observation(sites, shot, torch.zeros_like(shot), generator, states=2)
    photons = photons.reshape(2, n, *sites.shape[1:]).transpose(0, 1)
    scale = batch["read"].reshape(n, 1, 1, 1).sqrt()
    shape = photons[:, 0].shape

    def electronic_read():
        return torch.randn(shape, device=truth.device, generator=generator) * scale

    # Each state has the specified read variance. Opposite read perturbations
    # share one electronic midpoint across both levels of photographed detail.
    common = (0.75**0.5) * electronic_read()
    perturbation = 0.5 * electronic_read()
    electronics = torch.stack((common - perturbation, common + perturbation), dim=1)
    raw = (photons[:, :, None] + electronics[:, None]).flatten(0, 2)
    out = {
        k: v.repeat_interleave(4, dim=0) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }
    out["target"] = scenes.transpose(0, 1).repeat_interleave(2, dim=1).flatten(0, 1)
    out["raw"] = raw.clamp(-0.025, 1)
    out["differential_photo"] = True
    return out


def photographed_contrast_risk(z, batch):
    """Preserve the true signed change and penalize changes past its support."""
    output = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    truth = batch["target"]
    n = len(truth) // 4

    def contrast(value):
        states = value.reshape(n, 2, 2, *value.shape[1:]).mean(2)
        return 0.5 * (states[:, 1] - states[:, 0])[..., 8:-8, 8:-8]

    actual, prediction = contrast(truth), contrast(output)
    # Averaging each pair cancels the first-order read response. Shot noise
    # in the *change* comes from the independent Poisson increments only.
    shot = batch["shot"][::4].reshape(n, 1, 1, 1)
    shot_floor = 0.5 * shot * actual.abs() + (2 / 65535) ** 2

    def local_mean(image):
        return F.avg_pool2d(image, 12, 8)

    power = local_mean(actual.square())
    floor = local_mean(shot_floor) / 12
    difference = prediction - actual
    # Use one reference amplitude per color and image for the unchanged exterior.
    # A near-constant bit of the source must not dominate the entire trajectory.
    unit = power + 0.06 * power.mean((-2, -1), keepdim=True) + floor
    return torch.log1p(local_mean(difference.square()) / unit).mean()
