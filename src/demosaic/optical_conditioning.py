"""Lens-conditioned spatial detail in the existing half- and quarter-resolution encoder."""

import torch
from torch import nn
from torch.nn import functional as F


def optical_coordinates(flow, sigma):
    """Bound signed native-pixel offsets and PSF variances, retaining zero for ideal optics."""
    magnitude = flow.reshape(len(flow), 2, 2, *flow.shape[-2:]).square().sum(2)
    offsets = flow / (1 + magnitude.repeat_interleave(2, dim=1)).sqrt()
    variance = sigma.square().expand(-1, -1, *flow.shape[-2:])
    return torch.cat((offsets, magnitude / (1 + magnitude), variance / (1 + variance)), 1)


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
