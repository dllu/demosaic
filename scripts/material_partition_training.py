"""Identify the measured and residual paths using finite material interventions."""

import torch
from torch.nn import functional as F


def material_partition_loss(aux, batch):
    """Penalize compensating wire responses inside supports and beyond their ends.

    Each comparison changes one strand family and preserves the background, optics
    and noise on unchanged detector sites. The two parts still train against their
    ordinary joint RGB target. Only a measured carrier correlated with a known
    strand earns the separate interior constraint.
    """
    def states(x):
        return x.unflatten(0, (4, -1))

    truth = states(batch["target"])
    base, band, unit = (states(aux[k]) for k in ("base_radiance", "measured_band", "unit_band"))
    detector = states(batch["detector_expectation"])
    shot, read = (batch[k][:len(truth[0]), None, None, None] for k in ("shot", "read"))
    cut = (..., slice(8, -8), slice(8, -8))

    def highpass(x):
        return (x - F.avg_pool2d(x, 13, 1, 6, count_include_pad=False))[cut]

    def pool(x):
        return F.avg_pool2d(x, 32, 16)

    losses = []
    for off, on in ((0, 1), (2, 3), (0, 2), (1, 3)):
        delta = truth[on] - truth[off]
        t = highpass(delta)
        a, b = base[on] - base[off], band[on] - band[off]
        with torch.no_grad():
            u = highpass(unit[on] - unit[off])
            power = pool(t.square())
            floor = pool((shot * truth[off].clamp_min(0) + read)[cut]) / 256 + (2 / 65535)**2
            agreement = pool(t * u).clamp_min(0).square() / (
                (power + floor) * (pool(u.square()) + floor)
            )
            denom = power + floor
            # Omit the complete optical footprint and four extra native pixels.
            changed = (detector[on] != detector[off]).any(1, keepdim=True).float()
            changed = F.interpolate(changed, scale_factor=2, mode="nearest")
            changed = torch.maximum(changed, (delta.abs().amax(1, keepdim=True) > 1e-7).float())
            exterior = (F.max_pool2d(changed, 49, 1, 24) - F.max_pool2d(changed, 9, 1, 4))[cut]
            active = changed[cut].sum((-2, -1), keepdim=True).clamp_min(1)
            energy = t.square().sum((-2, -1), keepdim=True) / active
            noise = floor.mean((-2, -1), keepdim=True)
        # A true color can reverse contrast relative to green. The projection
        # uses that channel's own signed target and accepts either image polarity.
        opposite = (-pool(highpass(a) * t) / denom).clamp_min(0)
        interior = (agreement * F.smooth_l1_loss(
            opposite, torch.zeros_like(opposite), beta=0.15, reduction="none"
        )).mean()
        # Squaring before summing the paths distinguishes a quiet exterior
        # from two large but mutually cancelling predictions.
        spill = ((a[cut].square() + b[cut].square()) * exterior).sum((-2, -1), keepdim=True)
        spill = spill / exterior.sum((-2, -1), keepdim=True).clamp_min(1)
        visible = energy / (energy + noise)
        exterior_loss = (visible * torch.log1p(spill / (0.02 * energy + noise))).mean()
        losses.append(interior + exterior_loss)
    return torch.stack(losses).mean()
