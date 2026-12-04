"""Local evidence for repeating detail and a noise-conditioned Bayer reconstruction readout."""

import math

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


class BoundarySpectralSupport(nn.Module):
    """Combine learned directional evidence with the likelihood of a finite wire on each color."""

    def __init__(self):
        super().__init__()
        self.learned = SpatialSpectralSupport()
        radius = 19
        axis = torch.arange(-radius, radius + 1, dtype=torch.float32)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        masks = [torch.ones_like(x), torch.zeros_like(x)]
        active = [True, False]
        for orientation in range(8):
            angle = orientation * math.pi / 4
            position = x * math.cos(angle) + y * math.sin(angle)
            for distance in (-13.0, -8.5, -4.5, -1.5, 1.5, 4.5, 8.5, 13.0):
                masks.append(position > distance)
                active.append(distance < 0)
        self.register_buffer("masks", torch.stack(masks)[:, None].float(), persistent=False)
        self.register_buffer("central", torch.tensor(active)[None, :, None, None], persistent=False)
        priors = [math.log(0.25)] * 2 + [math.log(0.5 / (len(masks) - 2))] * (len(masks) - 2)
        self.register_buffer(
            "log_prior", torch.tensor(priors)[None, :, None, None], persistent=False
        )

    @staticmethod
    def log_evidence(cross, energy, mean, variance):
        """Gaussian marginal log likelihood relative to a zero-amplitude wire."""
        scale = 1 + variance * energy
        return (
            mean * cross + 0.5 * variance * cross.square() - 0.5 * energy * mean**2
        ) / scale - 0.5 * scale.log()

    def forward(self, template, observed, variance, colors):
        indices = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(template)

        def color_sums(values):
            ordered = values.gather(1, indices)
            return torch.cat(
                (ordered[:, :1], ordered[:, 1:3].sum(1, keepdim=True), ordered[:, 3:]), 1
            )

        cross = color_sums(template * observed / variance)
        energy = color_sums(template.square() / variance)
        h, w = template.shape[-2:]
        stats = torch.cat((cross, energy), 1)
        # The full, empty, and 64 half-plane hypotheses use precisely the same
        # detector observations. Zero outside the detector contributes no evidence.
        pooled = F.conv2d(
            stats.reshape(-1, 1, h, w), self.masks, stride=3, padding=self.masks.shape[-1] // 2
        )
        pooled = pooled.reshape(len(stats), 6, *pooled.shape[1:])
        cross, energy = pooled[:, :3], pooled[:, 3:].clamp_min(0)
        gx, ge = cross[:, 1], energy[:, 1]
        green_likelihood = self.log_evidence(gx, ge, 1.0, 0.6)
        green = ((gx + 1) / (ge + 1)).clamp(0.15, 3)
        common = self.log_evidence(cross, energy, green[:, None], 0.18**2)
        independent = self.log_evidence(cross, energy, 0.0, 1.3**2)
        color_models = torch.stack(
            (
                torch.full_like(cross, math.log(0.22)),
                common + math.log(0.56),
                independent + math.log(0.22),
            )
        )
        evidence = color_models.logsumexp(0)
        # The optical PSF and template estimation correlate nearby measurements.
        location = (
            0.5 * (green_likelihood + evidence[:, 0] + evidence[:, 2]) + self.log_prior
        ).softmax(1) * self.central
        probabilities = color_models.softmax(0)
        shared_mean = (green[:, None] + 0.18**2 * cross) / (1 + 0.18**2 * energy)
        separate_mean = (1.3**2 * cross) / (1 + 1.3**2 * energy)
        ratio = (probabilities[1] * shared_mean + probabilities[2] * separate_mean) / green[:, None]
        ratio = torch.cat((ratio[:, :1], torch.ones_like(ratio[:, :1]), ratio[:, 2:]), 1)
        gain = (location[:, None] * ratio.clamp(-1.3, 2.6)).sum(2)
        # The strided hypotheses are centered at packed coordinates 0, 3, 6, ...
        size = (3 * (gain.shape[-2] - 1) + 1, 3 * (gain.shape[-1] - 1) + 1)
        sampled = F.interpolate(gain, size=size, mode="bilinear", align_corners=True)
        posterior = F.pad(sampled, (0, (w - 1) % 3, 0, (h - 1) % 3), mode="replicate")
        return self.learned(template, observed, variance, colors) * (
            0.5 + posterior.clamp(-0.5, 1.5)
        )
