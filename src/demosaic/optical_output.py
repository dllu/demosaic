"""Calibrated PSF response in the decoder's existing RGB convolution."""

import torch
from torch import nn
from torch.nn import functional as F


class OpticalOutputKernel(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        if mode not in ("uniform", "measured"):
            raise ValueError(f"Unknown optical kernel conditioning {mode!r}")
        self.mode = mode
        self.coefficients = nn.Parameter(torch.zeros(3, 2, channels))

    def kernel_delta(self):
        # A constant native feature has zero interior response at every PSF.
        axial, diagonal = self.coefficients.unbind(1)
        center = -axial - diagonal
        a, d = axial / 4, diagonal / 4
        return torch.stack((d, a, d, a, center, a, d, a, d), -1).unflatten(-1, (3, 3))

    def forward(self, features, weight, factor):
        delta = self.kernel_delta()
        if self.mode == "measured":
            # Evaluate all six rows against the same decoder features in one convolution.
            base, detail = F.conv2d(features, torch.cat((weight, delta)), padding=1).chunk(2, 1)
            return base + factor * detail
        kernels = weight + factor.unsqueeze(2) * delta
        if len(kernels) == 1:
            return F.conv2d(features, kernels[0], padding=1)
        n, _, h, w = features.shape
        return F.conv2d(
            features.reshape(1, -1, h, w), kernels.flatten(0, 1), padding=1, groups=n
        ).reshape(n, 3, h, w)


def output_factor(width, known, *, support=None, raw=None, cutoff=None, shot=None, read=None):
    variance = width.square()
    factor = known * (variance / (1 + variance))
    if support is None:
        return factor
    from .optical_conditioning import measured_psf_support

    # Require corroboration at both scales. A distant high-contrast feature
    # within the large window alone cannot authorize a local PSF correction.
    local = measured_psf_support(raw, shot, read, window=3)
    margin = (cutoff - raw) / (3 * (shot * raw.clamp_min(0) + read).sqrt() + 3 / 65535)
    margin = margin.amin(1, keepdim=True).clamp(0, 1)
    visible = -F.max_pool2d(-margin, 3, stride=1, padding=1)
    return factor * F.interpolate(
        support * local * visible, scale_factor=2, mode="bilinear", align_corners=False
    )
