"""Optional deterministic measurement-conditioned rectified flow for a bound packed parent."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import mosaic


class DetailFlow(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.features = nn.Conv2d(12 + 12 + 4 + 4 + 4 + 12 + 1, width, 3, padding=1)
        self.semantic = nn.Conv2d(32, width, 1)
        self.low = nn.Sequential(
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * width, width, 3, padding=1),
        )
        self.out = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.SiLU(), nn.Conv2d(width, 12, 1)
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def velocity(self, state, parent, raw, variance, colors, t, embedding):
        scale = (
            0.008
            + variance.mean(1, keepdim=True).clamp_min(0).sqrt()
            + 0.08 * raw.mean(1, keepdim=True).clamp(0, 1)
        )
        sd = (variance + 1 / 65535**2).sqrt()
        residual = (raw - mosaic(state, colors)) / sd
        phase = (
            F.one_hot(colors, 3).flatten(1).float()[..., None, None].expand(-1, -1, *raw.shape[-2:])
        )
        features = torch.cat(
            (
                F.pixel_unshuffle(state - parent, 2) / scale,
                F.pixel_unshuffle(parent, 2),
                raw,
                sd * 32,
                residual.clamp(-8, 8),
                phase,
                t.expand(-1, 1, *raw.shape[-2:]),
            ),
            1,
        )
        x = self.features(features) + self.semantic(embedding)
        low = self.low(F.avg_pool2d(x, 2, ceil_mode=True))
        x = F.silu(x + F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return F.pixel_shuffle(self.out(x).float() * scale, 2)

    @staticmethod
    def project(value, raw, variance, colors):
        spread = 3 * (variance + 1 / 65535**2).sqrt()
        measured = mosaic(value, colors)
        bounded = torch.maximum(measured, raw - spread)
        bounded = torch.where(raw >= 1 - 1 / 65535, bounded, torch.minimum(bounded, raw + spread))
        mask = F.one_hot(colors, 3).transpose(1, 2).float()[..., None, None]
        return value + F.pixel_shuffle(((bounded - measured)[:, None] * mask).flatten(1, 2), 2)

    def integrate(self, parent, raw, variance, colors, embedding, alpha, steps):
        if alpha == 0:
            return parent
        state = parent
        for i in range(steps):
            t = raw.new_full((len(raw), 1, 1, 1), i / steps)
            delta = self.velocity(state, parent, raw, variance, colors, t, embedding) / steps
            state = self.project(state + delta, raw, variance, colors)
        return torch.lerp(parent, state, alpha)


def attach_flow(model, parent_sha, path, *, alpha=1.0, steps=2):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or steps not in (1, 2, 3, 4):
        raise ValueError("Flow requires 1–4 steps and a finite strength between zero and one")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        model.config.restoration_backbone != "packed-unfolded"
        or parent_sha != state["parent_sha256"]
    ):
        raise ValueError("Flow checkpoint requires its exact trained deterministic parent")
    module = DetailFlow(state["width"])
    module.load_state_dict(state["ema"])
    model.detail_flow = module.to(next(model.parameters()).device).eval().requires_grad_(False)
    model.flow_alpha = alpha
    model.flow_steps = steps
