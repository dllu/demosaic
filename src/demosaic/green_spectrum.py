"""A DRUNet bottleneck input from the cross spectrum of the two measured green phases."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def coherent_green(z, colors, noise, clipped):
    """Estimate the locally coherent, zero-mean green signal on the native sensor grid."""
    b, _, h, w = z.shape
    width, hop = 64, 32
    with torch.autocast(z.device.type, enabled=False):
        phases = torch.arange(4, device=z.device)
        y, x = phases // 2, phases % 2
        green = torch.where(colors == 1, phases, 4).sort(dim=1).values[:, :2]
        gather = green[:, :, None, None].expand(-1, -1, h, w)
        pad = (hop, hop + (-w) % hop, hop, hop + (-h) % hop)
        padded_shape = (h + pad[2] + pad[3], w + pad[0] + pad[1])

        def windows(t):
            return F.pad(t, pad).unfold(2, width, hop).unfold(3, width, hop)

        sites = windows(z.gather(1, gather).float())
        valid = windows((~clipped.gather(1, gather)).float())
        taper = torch.hann_window(width, device=z.device)
        window = taper[:, None] * taper[None, :]
        weight = valid * window
        mean = (sites * weight).sum((-1, -2), keepdim=True) / weight.sum(
            (-1, -2), keepdim=True
        ).clamp_min(1e-8)
        measured = torch.fft.rfft2((sites - mean) * weight)
        fx = torch.fft.rfftfreq(width, device=z.device)
        fy = torch.fft.fftfreq(width, device=z.device)

        def phase_at(ix, iy):
            radians = math.pi * (ix[..., None, None] * fx + iy[..., None, None] * fy[:, None])
            return torch.polar(torch.ones_like(radians), radians)

        # The two green sublattices have different subpixel origins and independent sensor noise.
        aligned = measured * phase_at(x[green], y[green])[:, :, None, None].conj()
        cross = (aligned[:, 0] * aligned[:, 1].conj()).real
        noise_energy = weight.square().sum((-1, -2)).prod(1).sqrt()[..., None, None]
        noise_power = noise.reshape(-1, 1, 1, 1, 1).square() * noise_energy
        # Under independent Gaussian noise the real cross product has a Laplace tail.
        # The threshold corresponds to approximately one noise peak per analysis window.
        signal = (cross - 0.5 * math.log(width * width) * noise_power).clamp_min(0)
        gain = signal / (signal + 0.5 * noise_power + 1e-12)
        common = aligned.mean(1) * gain
        local = torch.fft.irfft2(
            common[:, None] * phase_at(x, y)[None, :, None, None], s=(width, width)
        )

        def overlap(tiles):
            grid_h, grid_w = tiles.shape[2:4]
            patches = tiles.flatten(-2).flatten(2, 3).transpose(2, 3)
            summed = F.fold(
                patches.reshape(b, -1, grid_h * grid_w), padded_shape, width, stride=hop
            )
            return summed[..., hop : hop + h, hop : hop + w]

        normalization = overlap(window.square().expand(b, 1, *local.shape[2:]))
        return F.pixel_shuffle(overlap(local * window) / normalization.clamp_min(1e-8), 2)


class GreenSpectrum(nn.Module):
    """Project native phase-consistent measurements once at the entrance to the bottleneck."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(64, 512, 1, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, z, colors, noise, clipped):
        band = coherent_green(z, colors, noise, clipped)
        relative = torch.asinh(band / (0.04 + 4 * noise))
        h, w = relative.shape[-2:]
        pad = (0, -w % 8, 0, -h % 8)
        if any(pad):
            relative = F.pad(relative, pad, mode="replicate")
        return self.projection(F.pixel_unshuffle(relative, 8))
