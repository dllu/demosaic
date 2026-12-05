"""Separate coherent scene response from repeat noise in physical training observations."""

import torch
from torch.nn import functional as F

from demosaic.unified_gat import signed_gat
from train_unified_materials import materials
from unified_training_data import PROFILES, native
from unified_training_optics import training_lens


def repeat_materials(scene, size, g, noise):
    """Two independent acquisitions of each absent/present pair, on the identical detector."""
    b = materials(scene, size, g, noise, natural_reflectance=True, return_expectation=True)
    before, after = b.pop("detector_mean").chunk(2)
    shot, read = noise
    common = torch.minimum(before, after)
    shared = torch.poisson(common / shot, generator=g) * shot
    shared += torch.randn(shared.shape, generator=g, device=shared.device) * read**0.5
    second = torch.cat(
        [
            shared + torch.poisson((sites - common) / shot, generator=g) * shot
            for sites in (before, after)
        ]
    )
    second = (second.clamp(-0.03, 1) * 65535).round() / 65535
    raw = torch.stack((b["raw"], second), 1).flatten(0, 1)
    return {
        **{k: v.repeat_interleave(2, dim=0) if torch.is_tensor(v) else v for k, v in b.items()},
        "raw": raw,
    }


def draw_repeats(pool, i, count, rng, g, kind):
    """Adjacent batch elements share all optics and radiance with independent sensor noise."""
    if kind == "materials":
        scene = pool.sources.batch(i + 46271, count // 4, rng)
        b = repeat_materials(
            scene, int(rng.choice([224, 256, 320])), g, PROFILES[int(rng.integers(3, 8))]
        )
    else:
        n = count // 2
        source = pool.native_sources if i % 3 == 0 else pool.sources
        scene = source.batch(i + 46271, n, rng)
        size = min(int(rng.choice([128, 224, 288])), scene.shape[1] // 8 * 8)
        shot, read = PROFILES[int(rng.integers(len(PROFILES)))]
        warp, field, known, truth = training_lens(
            n, size, g, device=scene.device, return_truth=True
        )
        frame = warp.sensor_frame.repeat_interleave(2, 0)
        if rng.random() < 0.70:
            warp = None
            field.zero_()
            truth.zero_()
        raw, c, wb, gt, matrix = native(
            scene,
            size,
            g,
            shot,
            read,
            flat=kind == "flat",
            repeats=2,
            return_matrix=True,
            lens=warp,
            natural_exposure=True,
            sensor_radiance=True,
        )
        sigma = raw.new_zeros(n, 3)
        sigma_prior = torch.rand(n, 1, device=raw.device, generator=g) < 0.4
        b = dict(
            raw=raw,
            sensor_frame=frame,
            colors=c,
            wb=wb,
            target=gt,
            matrix=matrix,
            domain=kind,
            mask=None,
            field=field.repeat_interleave(2, 0),
            available=known.repeat_interleave(2, 0),
            truth_field=truth.repeat_interleave(2, 0),
            sigma=sigma.repeat_interleave(2, 0),
            blur_prior=torch.where(sigma_prior, sigma, -1).repeat_interleave(2, 0),
            shot=raw.new_full((count,), shot),
            read=raw.new_full((count,), read),
        )
    b["normalization_scale"] = 2 ** (torch.rand(count, device=scene.device, generator=g) - 0.5)
    return b


def repeat_loss(z, b, *, materials):
    """Penalize variance at fixed radiance and attenuation of an observable finite material."""
    linear = signed_gat(z, b["shot"], b["read"], inverse=True)
    cut = (..., slice(8, -8), slice(8, -8))
    wb = b["wb"][::2, :, None, None]
    a, other = linear[::2][cut] * wb, linear[1::2][cut] * wb
    clean = b["target"][::2][cut]
    variance = (
        clean.clamp_min(0) * b["shot"][::2, None, None, None] + b["read"][::2, None, None, None]
    )
    variance = variance * wb.square()
    target = clean * wb

    def band(x):
        return x - F.avg_pool2d(x, 11, 1, 5, count_include_pad=False)

    def pool(x):
        return F.avg_pool2d(x, 32, 16)

    noise = pool(variance)
    detail = pool(band(target).square())
    # A dark, textureless surface should be repeatable. Clean edges retain their own
    # deterministic contrast, with a local allowance for uncertainty in the edge position.
    unit = (3 / 65535) ** 2 + 0.0036 * noise + 0.025 * detail
    repeat_error = a - other
    mean_error = (a + other) * 0.5 - target
    loss = torch.log1p(0.5 * pool(repeat_error.square()) / unit).mean()
    loss += 0.6 * torch.log1p(pool(mean_error.square()) / unit).mean()
    if materials:
        before, after = target.chunk(2)
        error_before, error_after = mean_error.chunk(2)
        template = band(after - before)
        error = band(error_after - error_before)
        power = pool(template.square())
        # A 32x32 window contains at least 256 sites of each color. Shrink unobservable
        # targets continuously towards zero weight instead of forcing perfect noisy wires.
        sensor_floor = sum(noise.chunk(2)) / 256 + (2 / 65535) ** 2
        response_error = pool(template * error) / (power + sensor_floor)
        loss += 4 * ((power / (power + sensor_floor)) * response_error.square()).mean()
    return loss
