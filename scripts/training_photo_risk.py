"""Independent exposures of ordinary training photographs for linear and display-domain risk."""

import torch
from torch.nn import functional as F

from demosaic.cfa import mosaic
from demosaic.color import render
from demosaic.unified_gat import signed_gat


def repeat_photo(batch, generator, *, bracket=False, paired_read=False):
    """Draw two independent exposures from each admitted clean camera target."""
    if batch["domain"] != "photo" or batch["mask"] is not None:
        raise ValueError("Repeat supervision requires exact ordinary camera radiance")
    if bracket and paired_read:
        raise ValueError("Isolating electronic noise requires equal photon exposures")
    batch = {
        key: value.repeat_interleave(2, dim=0) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    if bracket:
        # Alternate an independently exposed reading of the same underlying
        # scene with the original. Exposure is supervision, not a model input.
        n = len(batch["raw"]) // 2
        gain = torch.rand(n, device=batch["raw"].device, generator=generator)
        gain = torch.exp2(
            (0.6 + 2.4 * gain)
            * torch.where(torch.rand(n, device=gain.device, generator=generator) < 0.5, -1, 1)
        )
        relative = torch.stack((torch.ones_like(gain), gain), 1).flatten()
        batch["target"] = relative[:, None, None, None] * batch["target"]
        batch["exposure_ratio"] = relative
    irradiance = mosaic(batch["target"], batch["colors"]).clamp_min(0)
    shot, read = (batch[key][:, None, None, None] for key in ("shot", "read"))
    if paired_read:
        # One photoelectron realization, two ADC readouts. Both views keep
        # the detector's full read variance and have the same unclipped signal.
        counts = torch.poisson(irradiance[::2] / shot[::2].clamp_min(1e-8), generator=generator)
        photons = counts.repeat_interleave(2, 0) * shot
        batch["paired_read"] = True
    else:
        photons = torch.poisson(irradiance / shot.clamp_min(1e-8), generator=generator) * shot
    signal = torch.where(shot > 0, photons, irradiance)
    noise = torch.randn(signal.shape, device=signal.device, generator=generator) * read.sqrt()
    batch["raw"] = (signal + noise).clamp(-0.025, 1)
    return batch


def read_response_risk(z, teacher, batch):
    """Bound excess electronic-noise power separately from the mean reconstruction error."""
    pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    truth = batch["target"][::2]
    read = batch["read"][::2, None, None, None]
    cut = (..., slice(8, -8), slice(8, -8))

    # The two reads see the same photons. Differences have zero target for
    # all spatial frequencies, including visible wire and foliage detail.
    def energies(value):
        a, b = value[::2], value[1::2]
        delta = (a - b) * (0.5**0.5)
        error = (a + b) * 0.5 - truth
        return [F.avg_pool2d(v[cut].square(), 24, 16) for v in (delta, error)]

    variation, bias = energies(pred)
    baseline, baseline_bias = energies(teacher.detach())
    # The response term applies only where read noise can change the codes.
    # The companion mean-error term protects visible signal on the same patch.
    code = (2 / 65535) ** 2
    floor = read / 128 + code
    variance_ratio = torch.log((variation + floor) / (baseline + floor))
    mean_ratio = torch.log((bias + floor) / (baseline_bias + floor))
    return (
        (read / (read + code)) * F.softplus(variance_ratio, beta=3) + F.softplus(mean_ratio, beta=3)
    ).mean()


def bracket_risk(z, batch):
    """Measure bias across photon exposures where both views constrain the same radiance."""
    pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    truth = batch["target"]
    gain = batch["exposure_ratio"][:, None, None, None]
    err = (pred - truth) / gain
    # Only one long reading may clip. Compare the two recovered scene colors
    # where each has an uncensored measurement in the local Bayer neighborhood.
    valid = (batch["raw"] < batch["saturation_cutoff"]).float()
    visible = F.interpolate(valid.mean(1, keepdim=True), scale_factor=2, mode="nearest")
    visible = F.avg_pool2d(visible, 7, 1, 3, count_include_pad=False)
    variance = (
        truth.clamp_min(0) * batch["shot"][:, None, None, None] + batch["read"][:, None, None, None]
    ) / gain.square()
    precision = visible / (variance + (2 / 65535) ** 2)
    p, q = precision[::2], precision[1::2]
    total = (p + q).clamp_min(1e-8)
    combined = (err[::2] * p + err[1::2] * q) / total
    disagreement = err[::2] - err[1::2]
    common = torch.minimum(visible[::2], visible[1::2])

    def local_risk(error, weight, floor):
        cut = (..., slice(8, -8), slice(8, -8))
        power = F.avg_pool2d((error.square() * weight)[cut], 16, 12)
        unit = F.avg_pool2d((floor * weight)[cut], 16, 12) + (2 / 65535) ** 2
        return torch.log1p(power / unit).mean()

    pooled = local_risk(combined, torch.maximum(visible[::2], visible[1::2]), 0.08 / total)
    repeat = local_risk(disagreement, common, 0.08 * (variance[::2] + variance[1::2]))
    return pooled + 0.35 * repeat


def repeat_risk(z, batch):
    """Average paired reconstruction risk per source before taking logarithms."""
    with torch.autocast(z.device.type, enabled=False):
        pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
        truth = batch["target"].float()
        per_source = []
        for a, b in (
            (pred, truth),
            (
                render(pred, batch["wb"], batch["matrix"]),
                render(truth, batch["wb"], batch["matrix"]),
            ),
        ):
            a, b = (v[..., 8:-8, 8:-8] for v in (a, b))
            error = (a - b).square().mean((1, 2, 3)).reshape(-1, 2).mean(-1)
            power = b.square().mean((1, 2, 3)).reshape(-1, 2).mean(-1)
            # Bound the dark limit by the 16-bit code width. The per-scene
            # normalization preserves gradients on dark but observable structure.
            floor = (2 / 65535) ** 2 + 1e-6 * power
            per_source.append(torch.log1p(error / floor).mean())
        return 0.5 * (per_source[0] + per_source[1])


def local_mean_variance(batch, width, *, display):
    """Propagate photon and read noise of a constant Bayer patch through its color transform."""
    truth = batch["target"].float()
    a, b = (batch[k].reshape(-1, 1, 1, 1) for k in ("shot", "read"))
    # A Bayer patch has twice as many green observations as either red or blue.
    samples = truth.new_tensor([0.25, 0.5, 0.25])[None, :, None, None] * width**2
    variance = (a * truth.clamp_min(0) + b) / samples
    if not display:
        return variance
    transform = batch["matrix"] * batch["wb"][:, None]
    linear = torch.einsum("bij,bjhw->bihw", transform, truth)
    propagated = torch.einsum("bij,bjhw->bihw", transform.square(), variance)
    # Use the one-sided slope at display black and white. A neighboring
    # reconstruction can still cross into the viewable interval at either end.
    slope = torch.where(
        linear <= 0.0031308, 12.92, (1.055 / 2.4) * linear.clamp(0.0031308, 1).pow(1 / 2.4 - 1)
    )
    return propagated * slope.square()


def block_color_energy(residual, mask, width=32):
    """Squared native errors plus the energy of broad color errors at valid reference sites."""

    def pool(x):
        return F.avg_pool2d(x, width, width // 2)

    if mask is None:
        means = pool(residual)
        density = torch.ones_like(means)
        energy = pool(residual.square())
    else:
        density = pool(mask.float())
        observed = torch.where(mask.bool(), residual, 0)
        means = pool(observed) / density.clamp_min(1 / width**2)
        energy = pool(observed.square())
    mass = density.sum(1, keepdim=True)
    neutral = (means * density).sum(1, keepdim=True) / mass.clamp_min(1 / width**2)
    # The block projection is fitted separately for each reference CFA color.
    # A common brightness error and a persistent color cast both consume energy.
    # Alternating errors with zero block mean retain their original penalty.
    broad = density * (means.square() + (means - neutral).square())
    return (energy + 2 * broad).mean(1, keepdim=True), density.mean(1, keepdim=True)


def relative_reconstruction_risk(z, teacher, batch, *, noise_floor=False, block_color=False):
    """Upweight regions where the teacher has lower error against the same target."""
    with torch.autocast(z.device.type, enabled=False):
        rgb = signed_gat(z, batch["shot"], batch["read"], inverse=True)
        truth = batch["target"].float()
        valid = batch["mask"]
        domains = [(rgb, teacher.detach(), truth, valid)]
        if valid is None:
            display = [
                render(v, batch["wb"], batch["matrix"]) for v in (rgb, teacher.detach(), truth)
            ]
            domains.append((*display, None))
        losses = []
        for domain, (value, reference, target, mask) in enumerate(domains):
            cut = (..., slice(8, -8), slice(8, -8))
            if block_color and domain == 0:
                width = 32
                valid = None if mask is None else mask[cut]
                student, density = block_color_energy((value - target)[cut], valid, width)
                mentor, _ = block_color_energy((reference - target)[cut], valid, width)
            else:
                width = 24
                error = torch.cat([(x - target)[cut].square() for x in (value, reference)], dim=1)
                if mask is not None:
                    error = error * mask[cut].repeat(1, 2, 1, 1)
                    density = F.avg_pool2d(mask[cut].float().mean(1, keepdim=True), width, 16)
                else:
                    density = 1
                mse = F.avg_pool2d(error, width, 16)
                student, mentor = (v.mean(1, keepdim=True) for v in mse.chunk(2, 1))
            floor = (2 / 65535) ** 2 * density + 1e-12
            if noise_floor:
                variance = local_mean_variance(batch, width, display=domain == 1)[cut]
                if mask is not None:
                    variance = variance * mask[cut]
                floor = floor + F.avg_pool2d(variance.mean(1, keepdim=True), width, 16)
            excess = torch.log((student + floor) / (mentor + floor))
            risk = F.softplus(excess + 0.15, beta=2)
            if mask is None:
                losses.append(risk.mean())
            else:
                losses.append((risk * density).sum() / density.sum().clamp_min(1))
        return torch.stack(losses).mean()


def repeat_variance_risk(z, teacher, batch):
    """Penalize excess noise response on independent readings of the same exposure."""
    # Conditional on the clean scene, half the squared difference of independent
    # estimates is an unbiased estimate of their variance. Image detail cancels.
    with torch.autocast(z.device.type, enabled=False):
        pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
        teacher = teacher.detach().float()
        saturation = (batch["raw"] >= batch["saturation_cutoff"]).any(1, keepdim=True)
        both = ~(saturation[::2] | saturation[1::2])
        visible = F.interpolate(both.float(), scale_factor=2, mode="nearest")[..., 8:-8, 8:-8]
        linear_floor = local_mean_variance(batch, 8, display=False)[::2, :, 8:-8, 8:-8]
        delta = torch.cat((pred[::2] - pred[1::2], teacher[::2] - teacher[1::2]), 1)
        delta = delta[..., 8:-8, 8:-8]
        penalties = []
        for scale in (1, 4):
            # Compare both native noise and lower-frequency blotches. Neighborhoods
            # touching clipped observations cannot constrain recovered radiance.
            low = F.avg_pool2d(delta, scale, scale)
            valid = -F.max_pool2d(-visible, scale, scale)
            width = 16 // scale
            power = 0.5 * F.avg_pool2d(low.square() * valid, width, width)
            floor = F.avg_pool2d(F.avg_pool2d(linear_floor, scale, scale) * valid, width, width)
            density = F.avg_pool2d(valid, width, width)
            student, mentor = power.chunk(2, 1)
            excess = (student - mentor).clamp_min(0) / (mentor + floor + (2 / 65535) ** 2)
            penalties.append(
                (torch.log1p(excess) * density).sum() / (3 * density.sum()).clamp_min(1)
            )
        return torch.stack(penalties).mean()
