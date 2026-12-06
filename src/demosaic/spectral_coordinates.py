"""A linear-light spectral decomposition for one end-to-end signed-GAT decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import mosaic
from .sensor_optics import DetectorGrid
from .spectral_ca import CoherentBayerSpectrum, local_mean
from .unified_gat import signed_gat


def align_components(components, offsets):
    """Bring full-resolution measured bands into the green reference frame."""
    b, c, bands, h, w = components.shape
    red, blue = offsets.reshape(b, 2, 2, h, w).unbind(1)
    shift = torch.stack((red, torch.zeros_like(red), blue), 1)
    y, x = torch.meshgrid(
        torch.arange(h, device=offsets.device),
        torch.arange(w, device=offsets.device),
        indexing="ij",
    )
    grid = torch.stack(
        (2 * (x + 0.5 + shift[:, :, 0]) / w - 1, 2 * (y + 0.5 + shift[:, :, 1]) / h - 1), -1
    )
    return F.grid_sample(
        components.flatten(0, 1), grid.flatten(0, 1), padding_mode="border", align_corners=False
    ).reshape(b, c, bands, h, w)


class LinearSpectrumCoordinates(CoherentBayerSpectrum):
    """Predict the residual exposure while retaining a measured, locally corroborated component."""

    def __init__(self, *, green_reference=False):
        super().__init__(confirm=True, harmonics=True)
        self.finite_aperture = True
        self.directional_support = True
        self.optical_mix = nn.Parameter(torch.zeros(()))
        self.green_reference = green_reference
        self.orientation_output = False

    def forward(self, raw, colors, offsets, cutoff, shot, read, noise, *, grid=None):
        with torch.autocast(raw.device.type, enabled=False):
            if self.green_reference and grid is None:
                grid = DetectorGrid(raw, colors, offsets)
            if self.orientation_output:
                terms = self.separate(raw.float(), colors, shot, read, grid=grid, return_sectors=True)
                measured, optically_sharpened = (sum(parts) for parts in zip(*terms, strict=True))
            else:
                measured, optically_sharpened = self.separate(raw.float(), colors, shot, read, grid=grid)
            stochastic = ((shot > 0) | (read > 0)).to(raw.dtype)
            measured = measured * stochastic
            excess = optically_sharpened * stochastic - measured
            # Preserve the clipping decision when changing the detector's coordinates.
            # The two independent green phases measure a carrier already in the reference
            # frame. Reproject it onto the displaced red and blue sites for subtraction.
            removed = mosaic(measured, colors) if grid is None else grid.project(measured)
            residual = raw - removed
            residual_cutoff = cutoff - removed
            if grid is None:
                band, optical = align_components(
                    torch.stack((measured, excess), 2), offsets
                ).unbind(2)
            else:
                band, optical = measured, excess
            mix = self.optical_mix.sigmoid()
            if self.orientation_output:
                returned = torch.stack(
                    [(base + mix * (sharp - base)) * stochastic for base, sharp in terms], dim=1
                )
            else:
                returned = band + mix * optical

            # Three native RGB inputs expose the removed component, its calibrated
            # optical adjustment, and the signed change at the actual Bayer sites.
            phase_order = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(raw)
            local = local_mean(raw.float(), 9).gather(1, phase_order)
            low = torch.cat((local[:, :1], local[:, 1:3].mean(1, keepdim=True), local[:, 3:]), 1)
            low = F.interpolate(
                low, scale_factor=2, mode="bilinear", align_corners=False
            ).clamp_min(0)
            z = signed_gat(residual, shot, read)
            dc = signed_gat(low, shot, read)
            scaled = signed_gat(low + band, shot, read) - dc
            detail = signed_gat(low + band + optical, shot, read) - dc - scaled
            masks = F.one_hot(colors, 3).permute(0, 2, 1)[:, :, :, None, None]
            site_change = signed_gat(raw, shot, read) - z
            sites = F.pixel_shuffle((masks * site_change[:, None]).flatten(1, 2), 2)
            cues = torch.asinh(torch.cat((scaled, detail, sites), 1) / (0.018 + 3 * noise))
            return residual, z, residual_cutoff, returned, cues
