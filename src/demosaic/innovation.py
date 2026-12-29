"""A learned local update driven only by discrepancies on valid detector sites."""

import torch
from torch import nn
from torch.nn import functional as F

from .bayer_geometry import rectified_phases
from .cfa import unpack
from .sensor_optics import DetectorGrid
from .unified_frame import FrameUnifiedGAT
from .unified_gat import signed_gat
from .unified_naf import detector_blur


class InnovationDecoder(nn.Module):
    """Locally mix learned filters of the standardized Bayer residual.

    Context can change the filter coefficients, but every additive path starts
    with a bias-free linear operation on the innovation. A zero innovation
    therefore gives a zero correction even after training.
    """

    def __init__(self):
        super().__init__()
        self.near = nn.Conv2d(3, 12, 3, padding=1, bias=False)
        self.wide = nn.Conv2d(3, 12, 3, padding=2, dilation=2, bias=False)
        self.coefficients = nn.Sequential(
            nn.Conv2d(18, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, groups=24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 1),
        )
        self.readout = nn.Conv2d(24, 3, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, z, raw, colors, valid, shot, read, flow, widths, grid):
        b, _, h, w = z.shape
        linear = signed_gat(z, shot, read, inverse=True)
        sigma = widths.expand(b, 3, 1, 1)
        if grid is None:
            grid = DetectorGrid(raw, colors, None)
        expected = grid.project(detector_blur(linear, sigma))
        scale = (shot * expected.clamp_min(0) + read + (1 / 65535) ** 2).sqrt()
        # Ignore sub-code differences, including roundoff from GAT inversion.
        diff = raw - expected
        valid = valid & (raw > 1 / 65535) & ((shot + read) > 0)
        residual = torch.where(valid & (diff.abs() > 0.5 / 65535), diff / scale, 0).clamp(-4, 4)
        if flow is not None:
            residual = rectified_phases(residual, colors, flow)
        phases = torch.arange(3, device=z.device)[None, :, None, None, None]
        masks = (colors[:, None, :, None, None] == phases).float()
        masks = F.pixel_shuffle(masks.expand(-1, -1, -1, h // 2, w // 2).flatten(1, 2), 2)
        measured = unpack(residual) * masks
        noise = FrameUnifiedGAT.noise_scale(shot, read)
        offsets = z.new_zeros(1, 4, 1, 1) if flow is None else flow
        features = torch.cat(
            (
                z,
                masks,
                measured,
                sigma.expand(b, 3, h, w),
                offsets.expand(b, 4, h, w).clamp(-4, 4),
                noise.expand(b, 1, h, w),
                read.sqrt().expand(b, 1, h, w),
            ),
            1,
        )
        filters = torch.cat((self.near(measured), self.wide(measured)), 1)
        update = self.readout(filters * self.coefficients(features).sigmoid()).tanh()
        # Preserve the ADC-only path, bad sites and saturated cores exactly.
        return z + torch.where(unpack(valid), 0.5 * noise * update, 0)
