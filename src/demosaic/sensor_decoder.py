"""Bayer-supported local detail and monotone edge candidates in linear camera RGB."""

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import unpack
from .unified_gat import signed_gat


def box(x, width):
    """Separable mean, including only valid pixels at array edges."""
    p = width // 2
    x = F.avg_pool2d(x, (1, width), 1, (0, p), count_include_pad=False)
    return F.avg_pool2d(x, (width, 1), 1, (p, 0), count_include_pad=False)


def monotone_step(fraction, slope):
    """Sharpen a normalized transition. Positive slope keeps its midpoint and endpoints."""
    p = fraction.clamp(0, 1)
    left = p.pow(slope)
    return left / (left + (1 - p).pow(slope))


class EdgeProfile(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(4, 12, 1), nn.SiLU(), nn.Conv2d(12, 2, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, -2.0)

    def forward(self, base, current, shot, read, widths):
        # The two sides may have different RGB amplitudes. Only the geometry is shared.
        b, _, h, w = base.shape
        pad = F.pad(base, (3, 3, 3, 3), mode="replicate")

        def sample(offset, horizontal):
            x, y = (3 + offset, 3) if horizontal else (3, 3 + offset)
            return pad[..., y : y + h, x : x + w]

        def contrast(horizontal):
            return (sample(1, horizontal) - sample(-1, horizontal)).abs().mean(1, keepdim=True)

        horizontal = contrast(True) >= contrast(False)
        line = [torch.where(horizontal, sample(i, True), sample(i, False)) for i in range(-3, 4)]
        lo, hi = line[0], line[-1]
        step = hi - lo
        power = step.square().mean(1, keepdim=True)
        noise = (shot * base.clamp_min(0) + read).mean(1, keepdim=True) + 1e-7
        # Reject profiles which reverse direction, including paired edges on a narrow stroke.
        travel = sum((r - l).abs() for l, r in itertools.pairwise(line))
        backtrack = (travel - step.abs()).relu().mean(1, keepdim=True)
        scale = (power + noise).sqrt()
        straight = (1 - 3 * backtrack / scale).clamp(0, 1)
        snr = power / (power + 36 * noise)
        fraction = ((base - lo) * step).mean(1, keepdim=True) / (power + 1e-10)
        p = fraction.clamp(0, 1)
        mismatch = (base - lo - p * step).abs().mean(1, keepdim=True)
        aligned = (1 - 4 * mismatch / scale).clamp(0, 1)
        blur = widths.mean(1, keepdim=True).expand(b, 1, h, w).clamp(0, 1)
        features = torch.cat((straight, snr, aligned, blur), 1)
        sharpness, confidence = self.head(features).sigmoid().chunk(2, 1)
        profile = monotone_step(p, 1 + 2 * blur * sharpness)
        weight = straight * snr * aligned * confidence
        return torch.lerp(current, lo + profile * step, weight), straight * snr * aligned


class LocalFit(nn.Module):
    """Ridge fits of a constant and two quadratures per orientation and color.

    Locations are detector coordinates minus the local displacement, a first-order
    inverse of a smoothly varying lens field. Templates describe pixel-integrated
    radiance, so the only additional MTF factor is the supplied excess PSF.
    """

    def __init__(self):
        super().__init__()
        wave = torch.tensor([[1 / 3, 0], [0, 1 / 3], [1 / 4, 1 / 4], [1 / 4, -1 / 4]]) * math.pi
        self.register_buffer("wave", wave, persistent=False)
        y, x = torch.meshgrid(torch.arange(-4, 5), torch.arange(-4, 5), indexing="ij")
        kernel = (wave[:, 0, None, None] * x + wave[:, 1, None, None] * y).cos()
        kernel = kernel - kernel.mean((1, 2), keepdim=True)
        kernel /= kernel.square().sum((1, 2), keepdim=True)
        self.register_buffer("analysis", kernel[:, None], persistent=False)
        self.strength = nn.Parameter(torch.tensor(-2.5))
        self.threshold = nn.Parameter(torch.tensor(0.0))

    def estimate(self, raw, colors, valid, shot, read, flow, widths):
        b, _, h, w = raw.shape
        mask = F.one_hot(colors, 3).transpose(1, 2).reshape(b, 3, 2, 2)
        mask = mask.float().repeat(1, 1, h, w) * unpack(valid.float())
        y = unpack(raw)
        mean = box(mask * y, 5) / box(mask, 5).clamp_min(1e-5)
        # Limit the influence of an isolated low code. Mask clipped sites entirely.
        variance = shot * mean.clamp_min(0) + read + (2 / 65535) ** 2
        inv = mask / variance
        dc = box(inv, 9).clamp_min(1e-6)
        center = box(inv * y, 9) / dc
        yy, xx = torch.meshgrid(
            torch.arange(2 * h, device=y.device),
            torch.arange(2 * w, device=y.device),
            indexing="ij",
        )
        # The periods divide 24. Reducing coordinates also avoids large phase errors.
        kx, ky = self.wave.T[:, :, None, None]
        phi = xx.remainder(24) * kx + yy.remainder(24) * ky
        rx, ry, bx, by = flow.chunk(4, 1)
        zero = torch.zeros_like(rx)
        dx = torch.cat((rx, zero, bx), 1)
        dy = torch.cat((ry, zero, by), 1)
        phase = phi - dx[:, :, None] * kx - dy[:, :, None] * ky
        attenuation = torch.exp(-0.5 * widths[:, :, None].square() * (kx.square() + ky.square()))
        c, s = phase.cos() * attenuation, phase.sin() * attenuation

        def moment(v):
            return box((v * inv[:, :, None]).flatten(1, 2), 9).unflatten(1, (3, 4)) / dc[:, :, None]

        mc, ms = moment(c), moment(s)
        a = (moment(c * c) - mc.square()).clamp_min(0)
        d = (moment(s * s) - ms.square()).clamp_min(0)
        cross = moment(c * s) - mc * ms
        u = moment(c * y[:, :, None]) - center[:, :, None] * mc
        v = moment(s * y[:, :, None]) - center[:, :, None] * ms
        independent = a * d - cross.square()
        den = ((a + 0.012) * (d + 0.012) - cross.square()).clamp_min(1e-5)
        even = ((d + 0.012) * u - cross * v) / den
        odd = ((a + 0.012) * v - cross * u) / den
        signed = even * phi.cos() + odd * phi.sin()
        # A null option is needed for rank-deficient, clipped and noise-only patches.
        evidence = (u * even + v * odd).clamp_min(0) * dc[:, :, None] * 81
        support = (independent > 0.003) & (box(mask, 9)[:, :, None] >= 0.1)
        return signed, evidence * support

    def forward(self, current, fit, gain):
        signed, evidence = fit
        b, _, h, w = current.shape
        # Replace the corresponding local band, so an already correct reconstruction
        # receives approximately zero residual even at high contrast.
        present = F.conv2d(
            F.pad(current.reshape(-1, 1, h, w), (4,) * 4, mode="replicate"), self.analysis
        )
        present = present.reshape(b, 3, 4, h, w)
        power = (evidence - (6 + 12 * self.threshold.sigmoid())).relu()
        weight = power / (power + 10)
        # Keep at most two directions, with independent amplitudes in each color.
        top = weight.topk(2, dim=2)
        weight = torch.zeros_like(weight).scatter(2, top.indices, top.values)
        weight = weight / weight.sum(2, keepdim=True).clamp_min(1)
        residual = (weight * (signed - present)).sum(2)
        return current + self.strength.sigmoid() * gain * residual


class NoiseContext(nn.Module):
    """One smooth attenuation map, shared by all colors, phases and directions."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw, shot, read):
        avg = lambda x: F.avg_pool2d(x, 16, 16, ceil_mode=True, count_include_pad=False)
        mean = avg(raw)
        noise = shot * mean.clamp_min(0) + read + (2 / 65535) ** 2
        excess = (avg(raw.square()) - mean.square()).relu() / noise
        features = torch.cat(
            (
                mean.mean(1, True),
                excess.log1p().mean(1, True),
                noise.log().mean(1, True) / 16,
                excess.log1p().amax(1, True),
            ),
            1,
        )
        small = 0.75 + 0.25 * self.net(features).tanh()
        return F.interpolate(small, scale_factor=32, mode="bilinear", align_corners=False)[
            ..., : 2 * raw.shape[-2], : 2 * raw.shape[-1]
        ]


class SensorDecoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.edge = EdgeProfile()
        self.fit = LocalFit() if mode in ("local", "context") else None
        self.context = NoiseContext() if mode == "context" else None

    def forward(self, z, base, raw, colors, valid, shot, read, flow, widths):
        linear = signed_gat(z, shot, read, inverse=True)
        ref = signed_gat(base, shot, read, inverse=True)
        result, edge = self.edge(ref, linear, shot, read, widths)
        if self.fit is not None:
            fit = self.fit.estimate(raw, colors, valid, shot, read, flow, widths)
            gain = 0.75 if self.context is None else self.context(raw, shot, read)
            result = self.fit(result, fit, gain * (1 - edge))
        # Keep the calibrated ADC-only projection intact and avoid redistributing
        # values in saturated cores. Bound the change relative to the existing output.
        low = -F.max_pool2d(-ref, 5, 1, 2)
        high = F.max_pool2d(ref, 5, 1, 2)
        result = result.clamp(low.minimum(linear), high.maximum(linear))
        active = ((shot + read) > 0) & (F.max_pool2d(unpack(valid.float()), 5, 1, 2) > 0)
        return torch.where(active & (result != linear), signed_gat(result, shot, read), z)
