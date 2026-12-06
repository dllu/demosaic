"""PSF conditioning inside the existing DRUNet decoder residual blocks."""

import torch
from torch import nn
from torch.nn import functional as F


class OpticalDecoder(nn.Module):
    """Let supported PSF variance change the inputs to the native decoder's ReLUs."""

    def __init__(self, *, half_channels=128, full_channels=64):
        super().__init__()
        self.half_scale = nn.Conv2d(3, 4 * half_channels, 1, bias=False)
        self.full_scale = nn.Conv2d(3, 4 * full_channels, 1, bias=False)
        for layer in (self.half_scale, self.full_scale):
            nn.init.zeros_(layer.weight)

    @staticmethod
    def stage(stage, x, gains):
        x = stage[0](x)
        for block, gain in zip(list(stage.children())[1:], gains.chunk(4, dim=1), strict=True):
            before_relu = block.res[0](x)
            local = F.avg_pool2d(before_relu, 3, stride=1, padding=1, count_include_pad=False)
            # Zero variance and constant interior features both give the ordinary block.
            activation = torch.relu(before_relu + gain * (before_relu - local))
            x = x + block.res[2](activation)
        return x

    def forward(self, trunk, x, quarter_skip, half_skip, factor):
        half = F.avg_pool2d(factor, 2)
        x = self.stage(trunk.m_up2, x + quarter_skip, self.half_scale(half).tanh())
        return self.stage(trunk.m_up1, x + half_skip, self.full_scale(factor).tanh())
