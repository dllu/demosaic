"""Controlled finite-material interventions from a shared Poisson photon process."""

import torch
from torch.nn import functional as F

from demosaic.unified_gat import signed_gat


def coupled_observation(expectation, shot, read, generator):
    """Each of the four exposures has the correct marginal and shares photons up to the lower rate."""
    mean = expectation.reshape(4, -1, *expectation.shape[1:]).clamp_min(0)
    shot = shot.reshape(4, -1, 1, 1, 1)[0]
    read = read.reshape(4, -1, 1, 1, 1)[0]
    rates, permutation = mean.sort(dim=0)
    increments = torch.cat((rates[:1], rates.diff(dim=0)), dim=0)
    photons = torch.poisson(increments / torch.where(shot > 0, shot, 1), generator=generator) * shot
    counts = torch.where(shot > 0, photons, increments).cumsum(dim=0)
    noise = torch.randn(mean.shape[1:], device=mean.device, dtype=mean.dtype, generator=generator)
    return (
        torch.zeros_like(mean).scatter_(0, permutation, counts + read.sqrt() * noise).flatten(0, 1)
    )


def intervention_loss(z, batch):
    truth = batch["target"]
    pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    detector = batch["detector_expectation"].reshape(4, -1, *batch["raw"].shape[1:])
    pred, truth = (a.reshape(4, -1, *a.shape[1:]) for a in (pred, truth))
    shot = batch["shot"][: len(truth[0]), None, None, None]
    read = batch["read"][: len(truth[0]), None, None, None]
    losses = []
    for absent, present in ((0, 1), (2, 3), (0, 2), (1, 3)):
        actual = truth[present] - truth[absent]
        observed = pred[present] - pred[absent]
        # Where the finite PSF and both underlying targets are unchanged, the two
        # observations share the identical detector codes and the response should vanish.
        changed = actual.abs().amax(1, keepdim=True) > 1e-7
        sensor_changed = (detector[present] != detector[absent]).any(1, keepdim=True).float()
        changed = changed | F.interpolate(sensor_changed, scale_factor=2, mode="nearest").bool()
        expand = lambda w: F.max_pool2d(changed.float(), w, 1, w // 2)
        close, far = expand(5), expand(49)
        exterior = (far - close)[..., 8:-8, 8:-8]
        obs, target = (v[..., 8:-8, 8:-8] for v in (observed, actual))
        area = changed[..., 8:-8, 8:-8].sum((-2, -1), keepdim=True).clamp_min(1)
        power = target.square().sum((-2, -1), keepdim=True) / area
        variance = shot * truth[absent].clamp_min(0).mean((-2, -1), keepdim=True) + read
        floor = variance / 256 + (3 / 65535) ** 2
        confidence = (power / (power + floor)).detach()
        leak = (obs.square() * exterior).sum((-2, -1), keepdim=True) / exterior.sum(
            (-2, -1), keepdim=True
        ).clamp_min(1)
        # Regress the coupled response against the known finite contrast. It is
        # possible to fit an empty exterior by suppressing the entire material.
        gain_error = ((obs - target) * target).sum((-2, -1), keepdim=True) / (
            area * (power + floor)
        )
        losses.append(
            (
                confidence
                * (
                    torch.log1p(leak / (0.02 * power + floor))
                    + F.smooth_l1_loss(
                        gain_error, torch.zeros_like(gain_error), beta=0.15, reduction="none"
                    )
                )
            ).mean()
        )
    return torch.stack(losses).mean()
