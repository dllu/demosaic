"""Local evidence for repeating detail and a noise-conditioned Bayer reconstruction readout."""

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import mosaic


def box_mean(values, width):
    radius = width // 2
    # Distinct samples at detector boundaries, with their actual window normalization.
    horizontal = F.avg_pool2d(values, (1, width), 1, (0, radius), count_include_pad=False)
    return F.avg_pool2d(horizontal, (width, 1), 1, (radius, 0), count_include_pad=False)


class LocalSpectralSupport(nn.Module):
    """Estimate support from cross-phase agreement and the independently observed colors."""

    widths = (7, 15, 31)

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(18, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 1.0)

    def features(self, template, observed, variance, colors):
        green = (colors == 1)[:, :, None, None]
        weight = variance.clamp_min(1e-10).reciprocal()
        cross = template * observed * weight
        power = template.square() * weight
        groups = torch.cat(
            tuple(
                (values * sites).sum(1, keepdim=True)
                for sites in (green, ~green)
                for values in (cross, power)
            ),
            1,
        )
        features = []
        for width in self.widths:
            gxy, gxx, cxy, cxx = (box_mean(groups, width) * width**2).unbind(1)
            for xy, xx in ((gxy, gxx), (cxy, cxx)):
                z = xy / (1 + xx).sqrt()
                features.extend(
                    [z.clamp(-10, 15) * 0.25, (xy / (1 + xx)).clamp(-3, 4), torch.log1p(xx) * 0.3]
                )
        return torch.stack(features, 1)

    def forward(self, template, observed, variance, colors):
        return self.net(self.features(template, observed, variance, colors)).sigmoid()


class SpatialSpectralSupport(LocalSpectralSupport):
    """Localize finite patterns from cross-color evidence at native and coarse scales."""

    widths = (5, 13, 29, 57)

    def __init__(self):
        nn.Module.__init__(self)
        self.local = nn.Sequential(nn.Conv2d(24, 20, 1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(20, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=3, dilation=3),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.net = nn.Sequential(nn.Conv2d(36, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1))

    def forward(self, template, observed, variance, colors):
        local = self.local(self.features(template, observed, variance, colors))
        coarse = F.avg_pool2d(local, 4, 4, ceil_mode=True)
        context = F.interpolate(
            self.context(coarse), size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.net(torch.cat((local, context), 1)).sigmoid()


class SensorReadout(nn.Module):
    """Refine camera RGB from local Bayer innovations and the model's likelihood scale."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(40, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 12, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prediction, aligned, colors, offsets, shot, read, wb):
        pred = prediction.float()
        phases = F.pixel_unshuffle(pred, 2)
        # A bounded correction in local radiometric units keeps the same scale from
        # deep shadows to highlights. The interpolation uncertainty remains at zero noise.
        mean = box_mean(aligned, 7).clamp_min(0)
        noise = (shot * mean + read + 1e-10).sqrt()
        local = mean.mean(1, keepdim=True)
        scale = 0.001 + 0.07 * local + 2 * noise.mean(1, keepdim=True)
        trend = box_mean(phases, 7)
        innovation = (aligned - mosaic(pred, colors)) / scale
        geom = (
            torch.zeros_like(aligned) if offsets is None else F.avg_pool2d(offsets, 2).clamp(-4, 4)
        )
        pattern = colors.to(pred.dtype)[:, :, None, None].expand_as(aligned) - 1
        features = torch.cat(
            [
                (phases - trend).div(scale).clamp(-12, 12),
                trend.clamp_min(0).sqrt(),
                innovation.clamp(-12, 12),
                noise / scale,
                geom,
                pattern,
            ],
            1,
        )
        delta = self.net(features).float() * scale
        return pred + F.pixel_shuffle(delta, 2)


class CalibratedDetailReadout(nn.Module):
    """Fuse the measured and rectified Bayer inverses in local camera radiance units."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(30, 28, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(28, 28, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(28, 9, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.5)

    def forward(self, prediction, optical, raw, colors, offsets, shot, read):
        # The direct inverse uses untouched detector samples and the individual
        # displacement at every output pixel. Its edge, color and broad radiance
        # estimates have very different uncertainties at low and high photon counts.
        diff = optical - prediction
        low = box_mean(diff, 15)
        detail = diff - low
        luma = detail[:, 1:2]
        chroma = detail - luma
        level = box_mean(raw, 5).clamp_min(0)
        std = (shot * level + read + 1e-10).sqrt()
        scale = 0.001 + 0.06 * level.mean(1, keepdim=True) + 2 * std.mean(1, keepdim=True)
        geom = torch.zeros_like(raw) if offsets is None else F.avg_pool2d(offsets, 2).clamp(-4, 4)
        likelihood = (raw - mosaic(prediction, colors)) / scale
        features = torch.cat(
            (
                level.sqrt(),
                (std / scale).clamp(max=8),
                geom,
                likelihood.clamp(-8, 8),
                F.avg_pool2d(low, 2).div(scale).clamp(-8, 8),
                F.avg_pool2d(detail.abs(), 2).div(scale).clamp(max=8),
                F.avg_pool2d(optical, 2).clamp_min(0).sqrt(),
                F.avg_pool2d(prediction, 2).clamp_min(0).sqrt(),
                (level.amax(1, keepdim=True) > 0.95).float(),
                (level.mean(1, keepdim=True) / (std.mean(1, keepdim=True) + 1e-7)).log1p(),
            ),
            1,
        )
        gates = F.interpolate(
            self.net(features).float().sigmoid(),
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        broad, luminance, color = gates.chunk(3, 1)
        return prediction + broad * low + luminance * luma + color * chroma


class ChromaticSpectralSupport(nn.Module):
    """Infer each color's signed response to one directional carrier on its own CFA sites."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(72, 28, 1),
            nn.SiLU(),
            nn.Conv2d(28, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, template, observed, variance, colors):
        order = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(template)
        # For the green measurements the template comes from the opposite phase.
        # Red and blue samples were not used to propose the spectral peak.
        weight = variance.reciprocal()
        products = torch.cat(
            (
                (template * observed * weight).gather(1, order),
                (template.square() * weight).gather(1, order),
            ),
            1,
        )

        def regression(sums):
            xy, xx = sums.chunk(2, 1)
            return torch.cat(
                (
                    (xy / (1 + xx)).clamp(-4, 4),
                    (xy / (1 + xx).sqrt()).clamp(-12, 12) / 4,
                    torch.log1p(xx.clamp_min(0)) / 5,
                ),
                1,
            )

        features = []
        for width in (7, 19, 43):
            pooled = box_mean(products, width) * width**2
            features.append(regression(pooled))
        # Across an occlusion the centered large window mixes two surfaces.
        # Three orthogonal differences describe the four one-sided fits.
        near = F.pad(box_mean(products, 9) * 81, (4, 4, 4, 4), mode="replicate")
        h, w = template.shape[-2:]
        nw, ne, sw, se = [
            regression(near[:, :, y : y + h, x : x + w])
            for y, x in ((0, 0), (0, 8), (8, 0), (8, 8))
        ]
        features.extend(
            ((ne + se - nw - sw) * 0.25, (sw + se - nw - ne) * 0.25, (nw + se - ne - sw) * 0.25)
        )
        # Opponent-color detail may legitimately have the opposite sign in red or blue.
        return 0.7 + 1.7 * self.net(torch.cat(features, 1)).tanh()
