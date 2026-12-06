"""Measure Bayer-pattern bias independently of variance across detector readouts."""

import torch

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.color import render


def crossed_cfa_readouts(detector_rgb, shot, read, generator):
    """Sample two independent exposures per pattern from the same incident image.

    The image already includes optical blur and lateral displacement. Both axes
    preserve scene coordinates. For each repeat the order is pattern then scene.
    """
    if detector_rgb.ndim != 4 or detector_rgb.shape[1] != 3:
        raise ValueError("Expected camera-linear RGB incident on the CFA")
    n = len(detector_rgb)
    if shot.shape != (n,) or read.shape != (n,):
        raise ValueError("Supply a shot gain and read variance for each scene")
    patterns = torch.stack([color_indices(p, device=detector_rgb.device) for p in PATTERNS])
    colors = patterns.repeat_interleave(n, dim=0).repeat(2, 1)
    expected = torch.cat([mosaic(detector_rgb, p.expand(n, -1)) for p in patterns])
    expected = expected.clamp_min(0).repeat(2, 1, 1, 1)
    gain = shot.repeat(8)[:, None, None, None]
    variance = read.repeat(8)[:, None, None, None]
    safe_gain = torch.where(gain > 0, gain, 1)
    photons = torch.poisson(expected / safe_gain, generator=generator) * safe_gain
    electronic = torch.randn(expected.shape, device=expected.device, dtype=expected.dtype,
                             generator=generator)
    return torch.where(gain > 0, photons, expected) + variance.sqrt() * electronic, colors


def crossed_cfa_risk(prediction, target):
    """Return per-scene MSE, common error, pattern-dependent error and repeat variance.

    Target is NCHW. Predictions are 2 repeats × 4 CFA patterns × N × CHW,
    flattened along the exposure axis. A cross-product between independent
    readouts estimates each squared conditional bias without the noise floor.
    Their estimates may be negative on a finite sample. All three terms sum
    to the ordinary per-exposure MSE before or after a common linear filter.
    """
    n = len(target)
    if prediction.shape != (8 * n, *target.shape[1:]):
        raise ValueError("Expected two complete sets of four registered Bayer observations")
    a, b = (prediction.reshape(2, 4, *target.shape) - target).unbind(0)
    mean_a, mean_b = a.mean(0), b.mean(0)
    reduce = tuple(range(1, target.ndim))
    common = (mean_a * mean_b).mean(reduce)
    phase = ((a - mean_a) * (b - mean_b)).mean(0).mean(reduce)
    repeat = (0.5 * (a - b).square()).mean(0).mean(reduce)
    total = (0.5 * (a.square() + b.square())).mean(0).mean(reduce)
    return total, common, phase, repeat


def crossed_optical_batch(photo, size, generator, shot, read, *, pupil):
    """Draw one latent scene per eight reads and retain the physical incident color."""
    from paired_optical_training import optical_pair

    calibrated = pupil is not None
    pair = optical_pair(photo, size, generator, shot, read, shared_psf=calibrated,
                        pupil_model=pupil, retain_detector_rgb=True)
    n = len(photo)
    ix = slice(n, 2 * n) if calibrated else slice(n)
    raw, colors = crossed_cfa_readouts(pair["detector_rgb"][ix], pair["shot"][ix],
                                       pair["read"][ix], generator)
    batch = {k: pair[k][ix].repeat((8,) + (1,) * (pair[k].ndim - 1))
             for k in ("target", "wb", "matrix", "shot", "read", "field", "truth_field",
                       "sensor_frame", "available", "sigma", "blur_prior")}
    batch.update(raw=raw, colors=colors, domain="crossed_cfa", mask=None, crossed_cfa=True)
    return batch


def phase_and_repeat_loss(prediction, batch):
    """Emphasize repeat variance and reproducible CFA errors on known scene radiance."""
    n = len(prediction) // 8
    target = batch["target"][:n]
    rgb = render(prediction, batch["wb"], batch["matrix"])
    reference = render(target, batch["wb"][:n], batch["matrix"][:n])
    total_loss = 0
    # Retain the single-view error. The signed phase term cannot exceed that
    # error in magnitude, so the combined risk is positive for every batch.
    for estimate, truth, floor in ((prediction, target, (2 / 65535) ** 2),
                                   (rgb, reference, (0.5 / 255) ** 2)):
        total, _, phase, repeat = crossed_cfa_risk(estimate[..., 8:-8, 8:-8], truth[..., 8:-8, 8:-8])
        # Freeze each patch's scale so an uncertain dark exposure or a very
        # bright source cannot dominate the gradients across the corpus.
        scale = (total.detach() + floor).clamp_min(floor)
        total_loss = total_loss + ((total + 0.5 * phase + 0.25 * repeat) / scale).mean()
    return total_loss / 2
