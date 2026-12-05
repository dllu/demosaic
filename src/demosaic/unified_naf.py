"""Single-pass noise-conditioned restoration with native Bayer evidence and detector consistency."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .native_spectrum import measurement_features
from .sensor_optics import DetectorGrid
from .unified_frame import FrameUnifiedGAT, WindowAttention
from .unified_gat import LensEncoder, signed_gat


class EvidenceLens(LensEncoder):
    """Shrink blind displacement supported by inconsistent local color gradients."""

    def forward(self, z, colors, supplied, available, noise):
        flow, blur = super().forward(z, colors, supplied, available, noise)
        b = len(flow)
        vectors = F.adaptive_avg_pool2d(flow, 4).reshape(b, 2, 2, 16)
        center = vectors.mean(-1, keepdim=True)
        deviation = (vectors - center).square().sum(2).mean(-1, keepdim=True)
        signal = center.square().sum(2)
        gate = (1 - (0.025 + 0.125 * deviation) / signal.clamp_min(1e-8)).clamp(0, 1)
        blind = flow * gate.repeat_interleave(2, 1)[..., None]
        return torch.lerp(blind, flow, available), blur


class SensorBlock(nn.Module):
    def __init__(self, width, kernel, expansion):
        super().__init__()
        inner = width * expansion
        self.expand = nn.Conv2d(width, 2 * inner, 1)
        self.depth = nn.Conv2d(2 * inner, 2 * inner, kernel, padding=kernel // 2, groups=2 * inner)
        self.attend = nn.Conv2d(inner, inner, 1)
        self.reduce = nn.Conv2d(inner, width, 1)
        self.ffn = nn.Conv2d(width, 2 * inner, 1)
        self.out = nn.Conv2d(inner, width, 1)
        self.scales = nn.Parameter(torch.full((2, width, 1, 1), 0.05))

    @staticmethod
    def norm(x):
        # Accumulate across channels only, including when the convolutions run in half precision.
        return x * (x.float().square().mean(1, keepdim=True) + 1e-5).rsqrt().to(x.dtype)

    def forward(self, x, film):
        scale, bias = film
        a, b = self.depth(self.expand(self.norm(x) * scale + bias)).chunk(2, 1)
        features = a * b
        # Finite support keeps distant lamps out of the channel descriptor.
        context = F.avg_pool2d(features, 3, 1, 1, count_include_pad=False)
        x = x + self.scales[0].to(x.dtype) * self.reduce(
            features * (1 + self.attend(context).tanh())
        )
        a, b = self.ffn(self.norm(x)).chunk(2, 1)
        return x + self.scales[1].to(x.dtype) * self.out(a * b)


class SensorStage(nn.Module):
    def __init__(self, width, count, kernel, expansion):
        super().__init__()
        self.film = nn.Linear(64, 2 * width)
        self.blocks = nn.ModuleList(SensorBlock(width, kernel, expansion) for _ in range(count))

    def forward(self, x, meta):
        scale, bias = self.film(meta)[:, :, None, None].to(x.dtype).chunk(2, 1)
        film = (1 + scale, bias)
        for block in self.blocks:
            x = block(x, film)
        return x


def detector_blur(rgb, sigma):
    b, c, h, w = rgb.shape
    axis = torch.arange(-5, 6, device=rgb.device)
    kernel = (-0.5 * (axis / sigma.reshape(-1, 1).clamp_min(0.025)).square()).softmax(-1)
    x = rgb.reshape(1, b * c, h, w)
    x = F.conv2d(F.pad(x, (5, 5, 0, 0), mode="replicate"), kernel[:, None, None, :], groups=b * c)
    x = F.conv2d(F.pad(x, (0, 0, 5, 5), mode="replicate"), kernel[:, None, :, None], groups=b * c)
    return x.reshape(b, c, h, w)


class SensorNAF(FrameUnifiedGAT):
    def __init__(self):
        nn.Module.__init__(self)
        widths = (48, 96, 192, 384)
        self.lens = EvidenceLens(measured_flow=True)
        self.metadata = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(21 + 3 + 9 + 6, widths[0], 3, padding=1)
        self.half_band = nn.Conv2d(9 * 4, widths[1], 1)
        self.enc = nn.ModuleList(
            SensorStage(c, n, k, e)
            for c, n, k, e in zip(widths, (2, 3, 4, 7), (5, 5, 7, 7), (1, 2, 2, 2))
        )
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.attention = WindowAttention(channels=widths[-1], width=96)
        self.up = nn.ModuleList(
            nn.Sequential(nn.Conv2d(b, 4 * a, 1), nn.PixelShuffle(2))
            for a, b in zip(widths, widths[1:])
        )
        self.dec = nn.ModuleList(
            SensorStage(c, n, k, e) for c, n, k, e in zip(widths, (2, 3, 3), (5, 5, 7), (1, 2, 2))
        )
        self.head = nn.Conv2d(widths[0], 6, 3, padding=1)
        nn.init.normal_(self.head.weight, std=0.0005)
        nn.init.zeros_(self.head.bias)
        self.shot, self.read = 0.0, 0.0
        self.saturation_cutoff = 1 - 0.5 / 65535
        self.optical_sigma = None
        self.sensor_frame_geometry = True
        self.use_spectrum = True
        self.evidence_weighted_ridge = True

    def restore_sensor(
        self,
        sites,
        metadata,
        anchor,
        span,
        noise,
        packed,
        z,
        colors,
        flow,
        blur,
        cutoff,
        shot,
        read,
    ):
        h, w = anchor.shape[-2:]
        pad = (0, -w % 8, 0, -h % 8)

        def padded(t):
            return F.pad(t, pad, mode="replicate") if any(pad) else t

        bands = (
            measurement_features(
                z, colors, packed >= cutoff, noise, getattr(self, "color_gate", "two-sided")
            )
            if self.use_spectrum
            else z.new_zeros(len(z), 9, h, w)
        )
        grid = DetectorGrid(packed, colors, flow)
        footprint = grid.adjoint(torch.ones_like(packed))
        splat = grid.adjoint(z) / footprint.clamp_min(1e-5)
        cues = padded(torch.cat((sites, anchor / span, bands, splat / span, footprint), 1))
        native_bands = padded(bands)
        engine = getattr(self, "neural_engine", None)
        half_cues = None
        if (
            engine is not None
            and not self.training
            and cues.shape[-2:] == (engine.tile, engine.tile)
        ):
            half_cues = cues.half()
        if half_cues is not None and engine.accepts(half_cues):
            pred = engine(half_cues, native_bands.half(), metadata.half())[0]
            latent = None
        else:
            pred, latent = self.neural(cues, native_bands, metadata)
        delta, confidence = pred[..., :h, :w].float().chunk(2, 1)
        with torch.autocast(z.device.type, enabled=False):
            proposal = signed_gat(anchor + span * delta, shot, read, inverse=True)
            sigma = blur.mean((-1, -2))
            restored = self.detector_update(
                proposal, confidence, packed, colors, grid, flow, sigma, cutoff, span, shot, read
            )
        return restored, latent

    def detector_update(
        self, proposal, confidence, packed, colors, grid, flow, sigma, cutoff, span, shot, read
    ):
        with torch.autocast(packed.device.type, enabled=False):
            mu = grid.project(detector_blur(proposal, sigma))
            saturated = packed >= cutoff
            residual = torch.where(saturated, (cutoff - mu).clamp_min(0), packed - mu)
            # Unit gain for exact ADC samples; noisy sites use a bounded learned gain.
            exact = (shot == 0) & (read == 0)
            if getattr(self, "detector_prox", None) is not None:
                stochastic = self.detector_prox(
                    proposal,
                    residual,
                    mu,
                    saturated,
                    colors,
                    span,
                    shot,
                    read,
                    confidence,
                    flow,
                    sigma,
                )
                # Exact ADC observations carry no sampled noise. Preserve the optical
                # adjoint and one-sided clipping law for this limit, including mixed batches.
                if not torch.any(exact):
                    return stochastic
                adc = signed_gat(
                    proposal + detector_blur(grid.adjoint(residual), sigma), shot, read
                )
                return torch.where(exact, adc, stochastic)
            reliability = torch.where(exact, 1.0, torch.sigmoid(confidence - 2.5))
            weight = torch.where(saturated, 1.0, grid.project(reliability))
            correction = detector_blur(grid.adjoint(weight * residual), sigma)
            return signed_gat(proposal + correction, shot, read)

    def neural(self, sites, bands, metadata):
        # Training selects BF16. Evaluation honors the precision selected by the caller.
        enabled = self.training and sites.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16) if enabled else nullcontext():
            meta = self.metadata(metadata)
            x = self.stem(sites)
            x = self.enc[0](x, meta)
            skips = [x]
            for level, down in enumerate(self.down):
                x = down(x)
                if level == 0:
                    x = x + self.half_band(F.pixel_unshuffle(bands, 2))
                x = self.enc[level + 1](x, meta)
                if level < 2:
                    skips.append(x)
            latent = self.attention(x)
            x = latent
            for level in (2, 1, 0):
                x = self.dec[level](self.up[level](x) + skips[level], meta)
            return self.head(x), latent
