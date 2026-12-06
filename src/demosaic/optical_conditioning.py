"""Lens-conditioned spatial detail in the existing half- and quarter-resolution encoder."""

from importlib.util import find_spec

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


def measured_psf_support(packed, shot, read, *, window=9):
    """Estimate which neighborhoods contain optical detail above detector noise."""
    if window not in (3, 9):
        raise ValueError("PSF support uses 3 or 9 sensor samples per axis")
    shot = torch.as_tensor(shot, dtype=packed.dtype, device=packed.device)
    n = window**2
    mu = F.pad(packed.float(), (window // 2,) * 4, mode="replicate")
    variance = None
    # Merge three equally sized groups by their central moments. This keeps
    # a constant bright patch exactly flat even when its ADC noise is zero.
    groups = ((-1, 1), (-1, 3), (-2, 1), (-2, 3)) if window == 9 else ((-1, 1), (-2, 1))
    for axis, spacing in groups:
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
    return excess / (excess + (3 if window == 9 else 2))


def visible_psf_gain(raw, cutoff, shot, read, width, support, strength):
    """Native inverse-diffusion coefficient where all four phases resolve the PSF."""
    # A clipped phase cannot distinguish an optical shoulder from a hidden highlight.
    # Use the least certain phase in the 9x9 neighborhood used to estimate support.
    noise = (shot * raw.clamp_min(0) + read).sqrt() + 1 / 65535
    margin = ((cutoff - raw) / (3 * noise)).amin(1, keepdim=True).clamp(0, 1)
    visibility = -F.max_pool2d(-margin, 9, stride=1, padding=4)
    variance = width.square().mean(1, keepdim=True).clamp(max=4)
    return (
        0.5
        * strength
        * variance
        * F.interpolate(support * visibility, scale_factor=2, mode="bilinear", align_corners=False)
    )


def limited_psf_head(head, gain):
    """Undo part of the supplied blur along monotone slopes of the native encoder features."""

    if (
        head.is_cuda
        and torch.version.cuda
        and not torch.is_grad_enabled()
        and head.dtype == gain.dtype == torch.float32
        and gain.shape == (len(head), 1, *head.shape[-2:])
        and gain.device == head.device
        and (head.is_contiguous() or head.is_contiguous(memory_format=torch.channels_last))
        and head.numel() > 0
        and find_spec("triton") is not None
    ):
        from .optical_conditioning_cuda import limited_head

        return limited_head(head, gain)

    def difference(left, center, right, coefficient):
        a, b = center - left, right - center
        limit = 0.5 * torch.minimum(a.abs(), b.abs())
        limit = torch.where(a * b > 0, limit, 0)
        return (0.5 * coefficient * (a - b)).clamp(-limit, limit)

    # Both neighbors have the same CFA phase. An extremum along either axis
    # receives zero increment from that axis.
    dx = dy = 0
    if head.size(-1) > 4:
        dx = F.pad(
            difference(head[..., :-4], head[..., 2:-2], head[..., 4:], gain[..., 2:-2]),
            (2, 2, 0, 0),
        )
    if head.size(-2) > 4:
        dy = F.pad(
            difference(head[..., :-4, :], head[..., 2:-2, :], head[..., 4:, :], gain[..., 2:-2, :]),
            (0, 0, 2, 2),
        )
    return head + 0.5 * (dx + dy)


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
