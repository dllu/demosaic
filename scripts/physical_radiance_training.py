"""A proper radiance-mean score for signed photometric estimates under shot and read noise."""

import torch
from torch.nn import functional as F

from demosaic.unified_gat import signed_gat


def radiance_deviance(pred, target, shot, pedestal):
    """Bregman score with gradient (pred-target)/(pedestal + shot*max(pred,0)).

    The negative half-line has constant read variance. The series and the
    analytic Gaussian limit avoid dividing by tiny shot gains or subtracting
    nearly equal entropies. Pedestal is a strictly positive variance.
    """
    pp = torch.where(pred > 0, pred, 0)
    tp = target.clamp_min(0)
    pn, tn = pred - pp, target - tp
    variance = pedestal + shot * pp
    delta = tp - pp
    u = shot * delta / variance
    small = u.abs() < 0.02
    # At high predicted radiance, 1+u can round to zero for a black target.
    # Form the positive ratio from its own variances in that part of the range.
    away = torch.where(small, 1.0, u)
    log_ratio = torch.where(
        away < -0.5,
        ((pedestal + shot * tp) / variance).log(),
        torch.log1p(away.clamp_min(-0.5)),
    )
    quadratic = 0.5 + u * (-1 / 6 + u * (1 / 12 - u / 20))
    shape = torch.where(small, quadratic, ((1 + away) * log_ratio - away) / away.square())
    positive = delta.square() / variance * shape

    v = shot * pp / pedestal
    small_v = v < 0.02
    away_v = torch.where(small_v, 1.0, v)
    slope = (pp / pedestal) * torch.where(
        small_v, 1 + v * (-0.5 + v * (1 / 3 - v / 4)), torch.log1p(away_v) / away_v
    )
    return positive + (0.5 * (pn - tn).square() - pn * tp) / pedestal - tn * slope


def camera_mean_loss(z, batch):
    """Use only registered target samples and observables to weight a given prediction."""
    shot = batch["shot"].reshape(-1, 1, 1, 1)
    read = batch["read"].reshape(-1, 1, 1, 1)
    pred = signed_gat(z, shot, read, inverse=True)
    target = batch["target"]
    with torch.no_grad():
        raw = batch["raw"].detach()

        # Demosaicing ambiguity at edges can be much larger than electronic noise.
        # Estimate within-phase scene variation, subtract its expected noise power,
        # and retain the detector's original units at flat sites.
        def pool(x):
            return F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)

        local = pool(raw)
        power = (pool(raw.square()) - local.square()) * (49 / 48)
        structure = (power - read - shot * local.clamp_min(0)).clamp_min(0).mean(1, keepdim=True)
        pedestal = read + 0.375 * shot.square() + (2 / 65535) ** 2
        pedestal = pedestal + 0.05 * F.interpolate(
            structure, size=pred.shape[-2:], mode="bilinear", align_corners=False
        )
        clipped = (raw >= batch["saturation_cutoff"]).any(1, keepdim=True).float()
        visible = F.interpolate(F.max_pool2d(clipped, 5, 1, 2), scale_factor=2, mode="nearest") == 0
        valid = (
            visible.expand_as(target)
            if batch.get("mask") is None
            else visible & batch["mask"].bool()
        )
        valid = valid & (shot + read > 0)
    cut = (..., slice(8, -8), slice(8, -8))
    ok = valid[cut]
    truth = torch.where(ok, target[cut], pred[cut].detach())
    values = radiance_deviance(pred[cut], truth, shot, pedestal[cut])
    count = ok.sum((1, 2, 3))
    per_example = torch.where(ok, values, 0).sum((1, 2, 3)) / count.clamp_min(1)
    return per_example.sum() / (count > 0).sum().clamp_min(1)
