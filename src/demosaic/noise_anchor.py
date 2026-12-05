"""A variance-conditioned Malvar anchor for the signed-GAT encoder and its native skip."""

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import color_indices, malvar


def local_mean(x, width):
    radius = width // 2
    x = F.avg_pool2d(x, (1, width), 1, (0, radius), count_include_pad=False)
    return F.avg_pool2d(x, (width, 1), 1, (radius, 0), count_include_pad=False)


def levels(x):
    return (x, local_mean(x, 3), local_mean(x, 7), local_mean(x, 19))


class NoiseAnchor(nn.Module):
    """Estimate local linear MMSE gains on three bands using the interpolation impulse response."""

    def __init__(self):
        super().__init__()
        # Sum squared responses to unit noise impulses in the four independent Bayer
        # phases. Phase averaging removes any dependence on the Bayer tile origin.
        impulse = torch.zeros(4, 4, 32, 32)
        for i in range(4):
            impulse[i, i, 16, 16] = 1
        bands = levels(malvar(impulse, color_indices("RGGB")))
        variance = torch.stack(
            [(a - b).square().sum((0, 2, 3)) / 4 for a, b in zip(bands, bands[1:])]
        )
        self.register_buffer("band_variance", variance[:, None, :, None, None], persistent=False)

    def forward(self, anchor, noise):
        bands = levels(anchor)
        base = bands[-1]
        for i, width in enumerate((9, 15, 27)):
            residual = bands[i] - bands[i + 1]
            energy = local_mean(residual.square(), width)
            variance = self.band_variance[i] * noise.square()
            gain = (1 - variance / energy.clamp_min(1e-12)).clamp(0, 1)
            base = base + residual * gain
        # Preserve the exact deterministic anchor at zero noise.
        return torch.where(noise == 0, anchor, base)
