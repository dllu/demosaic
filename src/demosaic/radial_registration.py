"""Estimate lateral CA once per exposure from raw Bayer edge measurements."""

import numpy as np
import torch
from torch.nn import functional as F

from .formats import bayer_phases
from .lateral_ca import fit_radial_residual


def _smooth(planes, sigma):
    """Separable Gaussian with half-sample symmetry at the edge of each patch."""
    radius = int(4 * sigma + 0.5)
    axis = torch.arange(-radius, radius + 1, device=planes.device) / sigma
    kernel = (-0.5 * axis.square()).softmax(0)
    channels = planes.shape[1]
    padded = torch.cat(
        (planes[..., :radius].flip((-1,)), planes, planes[..., -radius:].flip((-1,))), -1
    )
    planes = F.conv2d(padded, kernel.expand(channels, 1, 1, -1), groups=channels)
    padded = torch.cat(
        (planes[..., :radius, :].flip((-2,)), planes, planes[..., -radius:, :].flip((-2,))), -2
    )
    return F.conv2d(padded, kernel[:, None].expand(channels, 1, -1, 1), groups=channels)


def _patch_peaks(band, reference, x, y, direction, side):
    """Correlate each color with green along nine radial trial displacements."""
    offsets = torch.arange(-2.0, 2.25, 0.5, device=band.device)
    shift = direction[:, :, None, None, None] * offsets[None, None, :, None, None]
    xx = x[:, :, None] + shift[:, :1]
    yy = y[:, :, None] + shift[:, 1:]
    grid = torch.stack(((xx + 0.5) * (2 / side) - 1, (yy + 0.5) * (2 / side) - 1), -1)
    batch, colors, trials, height, width, _ = grid.shape
    shifted = F.grid_sample(
        band[:, (0, 2)].reshape(batch * colors, 1, side, side),
        grid.reshape(batch * colors, trials * height, width, 2),
        align_corners=False,
    ).reshape(batch, colors, trials, height, width)
    shifted = shifted * ((xx >= 0) & (xx <= side - 1) & (yy >= 0) & (yy <= side - 1))
    dot = (shifted * reference[:, None, None]).sum((-1, -2))
    energy = shifted.square().sum((-1, -2)) * reference.square().sum((-1, -2))[:, None, None]
    scores = dot / energy.clamp_min(1e-24).sqrt()
    best = scores.argmax(2, keepdim=True)
    peak = scores.gather(2, best)
    left = scores.gather(2, (best - 1).clamp_min(0))
    right = scores.gather(2, (best + 1).clamp_max(trials - 1))
    curvature = 2 * peak - left - right
    valid = (best > 0) & (best < trials - 1) & (peak > 0.88) & (curvature > 0.002)
    displacement = offsets[best] + 0.25 * (right - left) / curvature.clamp_min(0.002)
    return displacement.squeeze(-1), (curvature * (peak - 0.87)).squeeze(-1), valid.squeeze(-1)


def validated_residual(profile, fits, folds, radius):
    """Keep a color correction only when it predicts shifts in unseen sensor quadrants."""
    from .lateral_ca import RadialCA

    candidate, details = fit_radial_residual(profile, fits, radius, reject_incompatible=True)
    rejected = list(details.get("rejected_channels", ()))
    validation = {}
    tables = []
    for channel, rows, ids in zip(("red", "blue"), fits, folds, strict=True):
        if len(rows) != len(ids):
            raise ValueError("Mismatched shift samples and sensor quadrants")
        groups = np.asarray(ids, dtype=int)
        # Patches intersecting an axis have fold -1. Never use these in validation
        # or its training subsets, to avoid sharing Bayer samples between folds.
        usable = groups >= 0
        quadrants = np.unique(groups[usable])
        errors, original = [], []
        if usable.sum() >= 24 and len(quadrants) >= 3 and channel not in rejected:
            samples = np.asarray(rows)
            for quadrant in quadrants:
                train = samples[usable & (groups != quadrant)]
                if len(train) < 8:
                    continue
                index = int(channel == "blue")
                training = [[], []]
                training[index] = train.tolist()
                fit, info = fit_radial_residual(profile, training, radius, reject_incompatible=True)
                if channel in info.get("rejected_channels", ()):
                    continue
                r, shift, _ = samples[groups == quadrant].T
                predicted = np.interp(r, fit.radii, getattr(fit, channel))
                nominal = np.interp(r, profile.radii, getattr(profile, channel))
                errors.extend(abs(shift - (predicted - nominal) * radius * r))
                original.extend(abs(shift))
        before = float(np.median(original)) if original else None
        after = float(np.median(errors)) if errors else None
        keep = bool(errors and len(errors) == usable.sum() and after < 0.9 * before)
        validation[channel] = {
            "tested": len(errors),
            "quadrants": len(quadrants),
            "nominal_median_px": before,
            "fitted_median_px": after,
            "selected": keep,
        }
        if not keep and channel not in rejected:
            rejected.append(channel)
        source = candidate if keep else profile
        tables.append(tuple(np.interp(candidate.radii, source.radii, getattr(source, channel))))
    details.update(rejected_channels=rejected, spatial_validation=validation)
    if len(rejected) == 2:
        return profile, details
    return RadialCA(candidate.radii, *tables), details


@torch.inference_mode()
def refine_radial(raw, pattern, profile, shot, read, *, device, validate=False):
    """Fit an exposure-wide radial residual to an embedded or identity calibration.

    Coordinates refer to the whole unrotated visible sensor. Sampling only small
    evenly spaced patches bounds device memory independently of sensor size.
    """
    height, width = raw.shape
    side = min(144, min(height, width) // 4 * 2)
    if side < 48:
        return profile, {"counts": [0, 0]}
    raw = torch.as_tensor(raw)
    rows, cols = (
        np.unique(np.linspace(0, length - side, n).astype(int) // 2 * 2)
        for length, n in ((height, 20), (width, 26))
    )
    origins = [(r, c) for r in rows for c in cols]
    radius = np.hypot(height, width) / 2
    axis = torch.arange(side, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    colors = torch.tensor(bayer_phases(pattern), device=device).reshape(2, 2)[yy % 2, xx % 2]
    mask = F.one_hot(colors.long(), 3).permute(2, 0, 1).float()[None]
    density = _smooth(mask, 1.25)
    yy, xx = yy[12:-12:2, 12:-12:2], xx[12:-12:2, 12:-12:2]
    knots = torch.tensor(profile.radii, device=device, dtype=torch.float32)
    tables = torch.tensor((profile.red, profile.blue), device=device, dtype=torch.float32)
    fits = [[], []]
    folds = [[], []]
    for start in range(0, len(origins), 24):
        batch = origins[start : start + 24]
        patches = torch.stack([raw[y : y + side, x : x + side] for y, x in batch]).to(
            device, torch.float32
        )[:, None]
        radiance = _smooth(patches * mask, 1.25) / density
        band = radiance - _smooth(radiance, 3)
        green = band[:, 1, 12:-12:2, 12:-12:2]
        origins_yx = torch.tensor(batch, device=device, dtype=torch.float32)
        cy, cx = (origins_yx + side / 2 - origins_yx.new_tensor([height / 2, width / 2])).unbind(1)
        distance = (cx.square() + cy.square()).sqrt()
        position = distance / radius
        variance = shot * patches.mean((1, 2, 3)).clamp_min(0) + read
        usable = (
            (position >= 0.12)
            & ((patches > 0.96).float().mean((1, 2, 3)) <= 0.1)
            & (green.square().mean((1, 2)) >= (0.5 * variance).clamp_min(1e-10))
        )
        rx = origins_yx[:, 1, None, None] + xx - width / 2
        ry = origins_yx[:, 0, None, None] + yy - height / 2
        r = (rx.square() + ry.square()).sqrt() / radius
        i = torch.searchsorted(knots, r.contiguous()).clamp(1, len(knots) - 1)
        fraction = ((r - knots[i - 1]) / (knots[i] - knots[i - 1])).clamp(0, 1)
        scale = torch.lerp(tables[:, i - 1], tables[:, i], fraction).transpose(0, 1)
        direction = torch.stack((cx, cy), 1) / distance.clamp_min(1)[:, None]
        shift, evidence, valid = _patch_peaks(
            band, green, xx + scale * rx[:, None], yy + scale * ry[:, None], direction, side
        )
        sample = torch.stack((position[:, None].expand_as(shift), shift, evidence), -1)
        if validate:
            quadrant = (cx >= 0).long() + 2 * (cy >= 0).long()
            quadrant[(cx.abs() < side / 2) | (cy.abs() < side / 2)] = -1
        for color, observations in enumerate(fits):
            selected = usable & valid[:, color]
            observations.extend(sample[:, color][selected].double().cpu().tolist())
            if validate:
                folds[color].extend(quadrant[selected].cpu().tolist())
    if validate:
        return validated_residual(profile, fits, folds, radius)
    return fit_radial_residual(profile, fits, radius, reject_incompatible=True)
