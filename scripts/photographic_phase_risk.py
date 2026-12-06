"""Local signed texture response and independent exposure variance on photographed materials."""

import torch
from torch.nn import functional as F


def _window_spectra(images, width):
    patches = images.unfold(-2, width, width // 2).unfold(-2, width, width // 2)
    taper = torch.hann_window(width, periodic=False, device=images.device)
    window = taper[:, None] * taper[None, :]
    centered = patches - (patches * window).sum((-1, -2), keepdim=True) / window.sum()
    return torch.fft.rfft2(centered * window, norm="forward"), window


def _texture_peaks(readings, truth, variance, width):
    """Score texture changes on real photos, with and without an occluding foreground.

    Inputs are two independent sets of four coupled observations in camera-linear units.
    The states are smooth, textured, occluded smooth and occluded textured. Only the
    clean target selects frequencies. The sensor noise floor suppresses weak projections.
    """
    if readings.shape[:2] != (2, 4) or readings.shape[2:] != truth.shape[1:] or len(truth) != 4:
        raise ValueError("Expected two exposures of four matched photographic states")
    if width < 8 or min(truth.shape[-2:]) < width:
        raise ValueError("The local Fourier window must fit inside the crop")
    change = truth[1::2] - truth[::2]
    observed = readings[:, 1::2] - readings[:, ::2]
    target, window = _window_spectra(change, width)
    current, _ = _window_spectra(observed, width)
    with torch.no_grad():
        fy = torch.fft.fftfreq(width, device=truth.device)[:, None]
        fx = torch.fft.rfftfreq(width, device=truth.device)[None, :]
        radius = (fx.square() + fy.square()).sqrt()
        eligible = (radius >= 0.055) & (radius <= 0.4)
        # A real-valued patch has conjugate duplicates on the vertical frequency axis.
        eligible &= (fx > 0) | (fy > 0)
        power = target.abs().square().mean(1)
        first = power.masked_fill(~eligible, -1).flatten(-2).argmax(-1)
        y = fy.flatten()[first // fx.numel()]
        x = fx.flatten()[first % fx.numel()]
        cross = (x[..., None, None] * fy - y[..., None, None] * fx).abs()
        nonparallel = cross > 0.4 * (x.square() + y.square()).sqrt()[..., None, None] * radius
        second = power.masked_fill(~(eligible & nonparallel), -1).flatten(-2).argmax(-1)
        peaks = torch.stack((first, second), -1)[:, None].expand(-1, truth.shape[1], -1, -1, -1)
        # Approximate the detector variance of a complex coefficient from the same local
        # patch. The Hann window's noise bandwidth is included in the normalization.
        var_change = variance[1::2] + variance[::2]
        tiles = var_change.unfold(-2, width, width // 2).unfold(-2, width, width // 2)
        floor = (tiles * window.square()).sum((-1, -2))[..., None] / width**4 + (2 / 65535)**2
        reference = target.flatten(-2).gather(-1, peaks)
        denominator = reference.abs().square() + floor
        confidence = reference.abs().square() / denominator
    estimate = current.flatten(-2).gather(-1, peaks[None].expand(2, *peaks.shape))
    return estimate, reference, denominator, confidence


def photographed_phase_risk(readings, truth, variance, width=32):
    """Confidence-weighted phase error of the mean reconstructed intervention."""
    estimate, reference, denominator, confidence = _texture_peaks(readings, truth, variance, width)
    response = (estimate.mean(0) - reference) * reference.conj() / denominator
    # The quadrature residual penalizes displaced detail, including a sign reversal.
    match = (confidence * response.abs().square()).sum() / confidence.sum().clamp_min(1.0)
    return match


def independent_texture_risk(readings, truth, variance, width):
    """Separate systematic complex transfer error from stochastic error at both orientations.

    Independent exposures share the latent material and phase. Their complex error
    cross-product measures squared bias in expectation. The denominator uses the
    noise of single exposures to weight locally visible texture. A separate term
    measures the stochastic variation of the response to the material intervention.
    """
    estimate, reference, denominator, confidence = _texture_peaks(readings, truth, variance, width)
    error_a, error_b = (estimate - reference).unbind(0)
    # p/(p+v) weights the squared relative error once. A zero target gets zero
    # weight while supported faint peaks retain a gradient in both quadratures.
    power = reference.abs().square()
    visible = power / power.clamp_min((2 / 65535) ** 2)
    weight = visible / denominator
    normalization = (visible * confidence).sum().clamp_min(1)
    bias = ((error_a * error_b.conj()).real * weight).sum() / normalization
    repeat = (0.5 * (error_a - error_b).abs().square() * weight).sum() / normalization
    return bias, repeat
