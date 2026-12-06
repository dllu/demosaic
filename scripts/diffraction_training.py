"""Simulate a circular entrance pupil on the twice-sampled photographic training grid."""

import math

import torch
from torch.nn import functional as F


def circular_pupil_blur(radiance, sigma_rgb):
    """Convolve with a positive, cell-integrated Airy intensity PSF before Bayer integration.

    The supplied widths match diffraction_sigma's Gaussian FWHM convention in native
    sensor pixels. The spatial kernel extends 24 native pixels from its center.
    """
    n, c, h, w = radiance.shape
    if sigma_rgb.shape != (n, c) or not torch.isfinite(sigma_rgb).all() or (sigma_rgb < 0).any():
        raise ValueError("Expected a finite nonnegative diffraction width per image and channel")
    half = 48
    axis = torch.arange(-half, half + 1, dtype=torch.float32, device=radiance.device) / 2
    wavelength_f_number = sigma_rgb.float()[:, :, None, None] / 0.437
    # Five-point Gauss–Legendre quadrature over each half-pixel square. In the
    # limit of a very narrow kernel the image stays in its originating cell.
    nodes = (-0.906179846, -0.538469310, 0.0, 0.538469310, 0.906179846)
    weights = (0.236926885, 0.478628670, 0.568888889, 0.478628670, 0.236926885)
    kernel = radiance.new_zeros(n, c, len(axis), len(axis), dtype=torch.float32)
    for y, wy in zip(nodes, weights, strict=True):
        for x, wx in zip(nodes, weights, strict=True):
            radius = torch.hypot((axis + 0.25*y)[:, None], (axis + 0.25*x)[None])
            arg = math.pi * radius / wavelength_f_number.clamp_min(0.035)
            amplitude = torch.where(arg > 1e-5, 2 * torch.special.bessel_j1(arg) / arg.clamp_min(1e-8), 1)
            kernel.add_(amplitude.square(), alpha=wy * wx)
    kernel = kernel / kernel.sum((-2, -1), keepdim=True)
    image = F.pad(radiance.float(), (half, half, half, half), mode="replicate")
    fft_shape = image.shape[-2:]
    padded = F.pad(kernel, (0, fft_shape[1]-kernel.shape[-1], 0, fft_shape[0]-kernel.shape[-2]))
    transfer = torch.fft.rfft2(padded.roll((-half, -half), (-2, -1)))
    blurred = torch.fft.irfft2(torch.fft.rfft2(image) * transfer, s=fft_shape)
    blurred = blurred[..., half:half+h, half:half+w]
    return torch.where(sigma_rgb[:, :, None, None] > 0, blurred, radiance)
