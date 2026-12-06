"""Controlled finite-material interventions from a shared Poisson photon process."""

import torch
from torch.nn import functional as F

from demosaic.unified_gat import signed_gat


def coupled_observation(expectation, shot, read, generator, *, states=4):
    """Each exposure has the correct marginal and shares photons up to the lower rate."""
    mean = expectation.reshape(states, -1, *expectation.shape[1:]).clamp_min(0)
    shot = shot.reshape(states, -1, 1, 1, 1)[0]
    read = read.reshape(states, -1, 1, 1, 1)[0]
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


def chromatic_transfer_loss(z, batch):
    """Measure each output channel against the best observed carrier in its neighborhood."""
    truth = batch["target"]
    pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    wb = batch["wb"][:, :, None, None]
    truth, pred = ((v * wb).reshape(4, -1, *v.shape[1:]) for v in (truth, pred))
    count = len(truth[0])
    wb = wb[:count]
    variance = (
        batch["shot"][:count, None, None, None] * wb * truth[0].clamp_min(0)
        + batch["read"][:count, None, None, None] * wb.square()
    )

    def band(x):
        return (x - F.avg_pool2d(x, 7, 1, 3, count_include_pad=False))[..., 8:-8, 8:-8]

    def pool(x):
        return F.avg_pool2d(x, 32, 16)

    floor = pool(variance[..., 8:-8, 8:-8]) / 256 + (2 / 65535) ** 2
    terms = []
    for absent, present in ((0, 1), (2, 3), (0, 2), (1, 3)):
        template = band(truth[present] - truth[absent])
        error = band(pred[present] - pred[absent]) - template
        power = pool(template.square())
        relative_power = power / floor
        best = relative_power.argmax(1, keepdim=True)
        strength = relative_power.gather(1, best)
        energy = (power + floor).gather(1, best)
        # Select a reference per pooled cell, allowing different materials
        # on either side of an occlusion. A constant red channel is supervised
        # by a green or blue carrier even when its own template has zero energy.
        cross = torch.stack([pool(error * t) for t in template.split(1, dim=1)], dim=1)
        selected = cross.gather(1, best[:, :, None].expand(-1, -1, 3, -1, -1)).squeeze(1)
        gain_error = selected / energy
        terms.append((torch.log1p(4 * gain_error.square()) * strength / (1 + strength)).mean())
    return torch.stack(terms).mean()


def occluded_transfer_loss(z, batch):
    """Measure continuation in the phase of a wire hidden behind an independent occluder."""
    linear = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    pred, truth, detector = [
        v.reshape(4, -1, *v.shape[1:])
        for v in (linear, batch["target"], batch["detector_expectation"])
    ]
    n = len(pred[0])
    shot, read = (batch[k][:n, None, None, None] for k in ("shot", "read"))
    templates = batch["unobstructed_opacity"].split(1, 1)

    def pooled(x):
        return F.avg_pool2d(x[..., 8:-8, 8:-8], 32, 8)

    terms = []
    for family, absent, present in ((0, 0, 1), (0, 2, 3), (1, 0, 2), (1, 1, 3)):
        delta = truth[present] - truth[absent]
        response = pred[present] - pred[absent]
        # Remove the complete PSF support and four additional native photosites.
        # The remaining paired measurements share the exact same photon and read draws.
        observed = (detector[present] != detector[absent]).any(1, keepdim=True)
        changed = F.interpolate(observed.float(), scale_factor=2, mode="nearest")
        changed = torch.maximum(changed, (delta.abs().amax(1, keepdim=True) > 1e-8).float())
        outside = 1 - F.max_pool2d(changed, 9, 1, 4)
        fraction = pooled(outside)
        density = fraction.clamp_min(1 / 1024)
        t = templates[family]
        # Weighted centering on the uncontaminated exterior prevents a bright
        # background or a broad exposure offset from registering as periodic texture.
        tmean = pooled(outside * t) / density
        energy = (pooled(outside * t.square()) / density - tmean.square()).clamp_min(0)
        cov = (
            pooled(outside * t * response) / density - tmean * pooled(outside * response) / density
        )
        signal = cov.square() / (energy + 1e-8)
        variance = pooled(shot * truth[absent].clamp_min(0) + read) / (256 * density)
        # Only windows straddling a real material termination have an observable
        # interior amplitude and a physically absent continuation of that phase.
        inside = pooled(changed)
        contrast = pooled(delta.square()) / inside.clamp_min(1 / 1024)
        floor = variance + (2 / 65535) ** 2
        weight = (inside * fraction * 4) * contrast / (contrast + floor)
        terms.append(
            (weight * torch.log1p(signal / (0.01 * contrast + floor))).sum()
            / weight.sum().clamp_min(1)
        )
    return torch.stack(terms).mean()


def material_shape_risk(z, batch):
    """Recover measured wire shape and the radiance inside the cells between wires."""
    pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    target = batch["target"]
    pred, target = [v.reshape(4, -1, *v.shape[1:]) for v in (pred, target)]
    n = len(pred[0])
    shot, read = [batch[k][:n, None, None, None] for k in ("shot", "read")]
    terms = []
    for absent, present in ((0, 1), (2, 3), (0, 2), (1, 3)):
        actual = (target[present] - target[absent])[..., 8:-8, 8:-8]
        error = (pred[present] - pred[absent])[..., 8:-8, 8:-8] - actual
        # Use the true, integrated radiance intervention, including translucent
        # material and color-dependent shadows. Each neighborhood sets its own scale.
        strength = F.max_pool2d(actual.abs().amax(1, keepdim=True), 31, 1, 15)
        variance = shot * target[absent][..., 8:-8, 8:-8].clamp_min(0) + read
        floor = variance / 96 + (2 / 65535) ** 2
        confidence = strength.square() / (strength.square() + 12 * floor)
        opacity = (actual.abs() / (strength + floor.sqrt())).clamp(0, 1)
        loss = F.smooth_l1_loss(
            error / (0.12 * strength + floor.sqrt()), torch.zeros_like(error), reduction="none"
        )
        for region in (opacity.square(), (1 - opacity).pow(4)):
            weight = confidence * region
            terms.append((weight * loss).sum() / weight.sum().clamp_min(1))
    return torch.stack(terms).mean()
