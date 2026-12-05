"""Camera-linear observation and learned optical inverse on the original Bayer sites."""

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import mosaic


class DetectorGrid:
    """Bilinear observation of pixel-integrated RGB and its discrete transpose."""

    def __init__(self, raw, colors, offsets):
        b, _, h, w = raw.shape
        self.shape = b, 3, 2 * h, 2 * w
        self.colors = colors
        self.native = offsets is None
        if self.native:
            return
        y, x = torch.meshgrid(
            torch.arange(h, device=raw.device), torch.arange(w, device=raw.device), indexing="ij"
        )
        phase = torch.arange(4, device=raw.device)[None, :, None, None]
        x = (2 * x + phase % 2).float().expand_as(raw)
        y = (2 * y + phase // 2).float().expand_as(raw)
        c = colors[:, :, None, None]

        # Invert green-grid -> detector coordinates by fixed-point iteration.
        # One further lookup handles a nonconstant lens field across a sample.
        def lookup(field, px, py):
            grid = torch.stack(((px + 0.5) / w - 1, (py + 0.5) / h - 1), -1)
            red = F.grid_sample(
                field[:, :2],
                grid.reshape(b, 4 * h, w, 2),
                padding_mode="border",
                align_corners=False,
            ).reshape(b, 2, 4, h, w)
            blue = F.grid_sample(
                field[:, 2:],
                grid.reshape(b, 4 * h, w, 2),
                padding_mode="border",
                align_corners=False,
            ).reshape_as(red)
            return (red * (c == 0)[:, None] + blue * (c == 2)[:, None]).unbind(1)

        dx, dy = lookup(offsets, x, y)
        dx, dy = lookup(offsets, x - dx, y - dy)
        x, y = x - dx, y - dy
        x, y = x.clamp(0, 2 * w - 1), y.clamp(0, 2 * h - 1)
        ix, iy = x.long(), y.long()
        fx, fy = x - ix, y - iy
        self.indices, self.weights = [], []
        for v, wy in ((0, 1 - fy), (1, fy)):
            for u, wx in ((0, 1 - fx), (1, fx)):
                self.indices.append(
                    (
                        (c * (2 * h) + (iy + v).clamp_max(2 * h - 1)) * (2 * w)
                        + (ix + u).clamp_max(2 * w - 1)
                    ).reshape(b, -1)
                )
                self.weights.append(wx * wy)

    def project(self, rgb):
        if self.native:
            return mosaic(rgb, self.colors)
        source = rgb.flatten(1)
        return sum(
            source.gather(1, idx).reshape_as(weight) * weight
            for idx, weight in zip(self.indices, self.weights)
        )

    def adjoint(self, values):
        if self.native:
            weights = F.one_hot(self.colors, 3).permute(0, 2, 1)[:, :, :, None, None]
            return F.pixel_shuffle((values[:, None] * weights).flatten(1, 2), 2)
        result = values.new_zeros(self.shape).flatten(1)
        for idx, weight in zip(self.indices, self.weights):
            result.scatter_add_(1, idx, (values * weight).flatten(1))
        return result.view(self.shape)


def green_guide(raw, colors):
    """Interpolate actual green samples without borrowing noise from red or blue."""
    mask = (colors == 1)[:, :, None, None].expand_as(raw)
    sites = F.pixel_shuffle(raw * mask, 2)
    counts = F.pixel_shuffle(mask.float(), 2)
    kernel = raw.new_tensor([[0.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 0.0]])[None, None]
    return F.conv2d(sites, kernel, padding=1) / F.conv2d(counts, kernel, padding=1).clamp_min(1)


def stable_rectification(raw, aligned, colors, offsets, wb, shot, read, *, grid=None):
    """Green-guided interpolation of differences, shrunk when the green guide is noisy."""
    if offsets is None:
        return aligned
    from .bayer_geometry import rectified_phases

    green = green_guide(raw, colors)
    guide = green / wb.clamp_min(0.05)[:, :, None, None]
    grid = DetectorGrid(raw, colors, offsets) if grid is None else grid
    predicted = grid.project(guide)
    corrected = mosaic(guide, colors) - rectified_phases(predicted, colors, offsets)
    high = green - F.avg_pool2d(green, 5, 1, 2, count_include_pad=False)
    power = F.avg_pool2d(high.square(), 10, 2, 4)
    noise = shot * F.avg_pool2d(green, 2).clamp_min(0) + read
    trust = (power - noise).clamp_min(0) / (power + noise + 1e-9)
    return aligned + trust * corrected


class OpticalReadout(nn.Module):
    """Condition a signed radiance update on detector residual, noise, and the supplied PSF."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(68, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 12, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, rgb, raw, colors, offsets, wb, shot, read, sigma, *, grid=None):
        b, _, h, w = raw.shape
        rgb = rgb.float()
        mean = F.avg_pool2d(raw, 7, 1, 3, count_include_pad=False).clamp_min(0)
        noise = (shot * mean + read + 1e-9).sqrt()
        level = mean.mean(1, keepdim=True)
        scale = 0.0005 + 0.055 * level + 1.6 * noise.mean(1, keepdim=True)
        geometry = raw.new_zeros(b, 4, h, w) if offsets is None else F.avg_pool2d(offsets, 2)
        grid = DetectorGrid(raw, colors, offsets) if grid is None else grid
        obs = grid.project(rgb)
        clipped = raw >= 0.995
        error = torch.where(clipped, (raw - obs).clamp_min(0), raw - obs)
        # The adjoint transports the signed innovation to its original sensor location.
        adjoint = F.pixel_unshuffle(grid.adjoint(error), 2)
        phases = F.pixel_unshuffle(rgb, 2)
        smooth = F.avg_pool2d(phases, 5, 1, 2, count_include_pad=False)
        # Cross-phase directional products reduce the bias from independent green noise.
        order = colors.argsort(dim=1, stable=True)
        g = (raw - mean).gather(1, order[:, :, None, None].expand_as(raw))[:, 1:3]
        cov = []
        for offset in ((0, 1), (1, 0), (1, 1), (1, -1)):
            dy, dx = offset
            z = F.pad(g, (1, 1, 1, 1), mode="replicate")
            left = z[:, :, 1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]
            right = z[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            cov.append(
                (left[:, 0:1] * right[:, 1:2] + left[:, 1:2] * right[:, 0:1]) / (2 * scale.square())
            )
        features = torch.cat(
            (
                (phases - smooth) / scale,
                (smooth.clamp_min(0) + 1e-7).sqrt(),
                adjoint / scale,
                error / scale,
                (raw - mean) / scale,
                clipped.float(),
                noise / scale,
                geometry.clamp(-6, 6),
                sigma.expand(b, 3, h, w),
                colors[:, :, None, None].expand_as(raw) - 1.0,
                *cov,
                level.sqrt(),
            ),
            1,
        )
        return rgb + F.pixel_shuffle(self.body(features.clamp(-12, 12)).float() * scale, 2)


def censored_normal_loss(model_mean, observed, variance, threshold=0.995):
    """Right-censored Gaussian approximation to the Poisson-plus-read-noise observation."""
    std = variance.clamp_min(1e-10).sqrt()
    return torch.where(
        observed >= threshold,
        -torch.special.log_ndtr(((model_mean - threshold) / std).clamp(-30, 30)),
        0.5 * ((model_mean - observed) / std).square(),
    )


def rectified_validity(packed, colors, offsets, threshold=0.985):
    """Require every contributing tap of the rectified bicubic phase to be below saturation."""
    valid = packed < threshold
    if offsets is None:
        return valid
    b, _, h, w = packed.shape
    phase = torch.arange(4, device=packed.device)[None, :, None, None]
    dx, dy = offsets[:, ::2], offsets[:, 1::2]

    def phase_shift(field):
        r, blue = [F.pixel_unshuffle(p[:, None], 2) for p in field.unbind(1)]
        return 0.5 * (r * (colors == 0)[:, :, None, None] + blue * (colors == 2)[:, :, None, None])

    x = torch.arange(w, device=packed.device) + phase_shift(dx)
    y = torch.arange(h, device=packed.device)[:, None] + phase_shift(dy)
    ix = x.floor().long()
    iy = y.floor().long()
    flat = valid.flatten(1)
    out = torch.ones_like(valid)
    for j in (-1, 0, 1, 2):
        for i in (-1, 0, 1, 2):
            used = ((x != ix) | (i == 0)) & ((y != iy) | (j == 0))
            idx = phase * h * w + (iy + j).clamp(0, h - 1) * w + (ix + i).clamp(0, w - 1)
            out &= ~used | flat.gather(1, idx.reshape(b, -1)).reshape_as(valid)
    return out
