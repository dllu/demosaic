"""Lens-conditioned spatial detail in the existing half- and quarter-resolution encoder."""

import torch
from torch import nn
from torch.nn import functional as F


def optical_coordinates(flow, sigma, psf_support=None):
    """Bound signed native-pixel offsets and PSF variances, retaining zero for ideal optics."""
    magnitude = flow.reshape(len(flow), 2, 2, *flow.shape[-2:]).square().sum(2)
    offsets = flow / (1 + magnitude.repeat_interleave(2, dim=1)).sqrt()
    variance = sigma.square().expand(-1, -1, *flow.shape[-2:])
    blur = variance / (1 + variance)
    if psf_support is not None:
        blur = blur * F.interpolate(
            psf_support, size=flow.shape[-2:], mode="bilinear", align_corners=False
        )
    return torch.cat((offsets, magnitude / (1 + magnitude), blur), 1)


def measured_psf_support(packed, shot, read):
    """Estimate which neighborhoods contain optical detail above detector noise."""
    n = 81
    mu = F.pad(packed.float(), (4, 4, 4, 4), mode="replicate")
    variance = None
    # Merge three equally sized groups by their central moments. This keeps
    # a constant bright patch exactly flat even when its ADC noise is zero.
    for axis, spacing in ((-1, 1), (-1, 3), (-2, 1), (-2, 3)):
        length = mu.size(axis) - 2 * spacing
        left, center, right = (mu.narrow(axis, i * spacing, length) for i in range(3))
        dl, dr = left - center, right - center
        between = (dl.square() + dr.square() + (dl - dr).square()) / 9
        if variance is None:
            variance = between
        else:
            a, b, c = (variance.narrow(axis, i * spacing, length) for i in range(3))
            variance = between + (a + b + c) / 3
        mu = center + (dl + dr) / 3
    variance = variance * (n / (n - 1))
    photon = shot * mu.clamp_min(0)
    noise = photon + read + (1 / 65535) ** 2 / 12
    excess = ((variance - noise) / noise).sum(1, keepdim=True)
    # Under a locally constant exposure, the variance of the sample variance
    # includes the Poisson fourth cumulant. Independent CFA phases add in power.
    uncertainty = (
        (2 / (n - 1) + shot.square() * photon / (n * noise.square())).sum(1, keepdim=True).sqrt()
    )
    excess = (excess / uncertainty - 2).clamp_min(0)
    return excess / (excess + 3)


class OpticalConditioning(nn.Module):
    def __init__(self):
        super().__init__()
        self.half_scale = nn.Conv2d(9, 128, 1, bias=False)
        self.quarter_scale = nn.Conv2d(9, 256, 1, bias=False)
        for projection in (self.half_scale, self.quarter_scale):
            nn.init.zeros_(projection.weight)

    @staticmethod
    def modulate(features, gain):
        local = F.avg_pool2d(features, 3, stride=1, padding=1, count_include_pad=False)
        return features + gain.to(features.dtype).tanh() * (features - local)
