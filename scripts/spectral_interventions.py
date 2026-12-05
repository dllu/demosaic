"""Matched detector exposures with one changed, finite family of colored wires."""

import torch
from torch.nn import functional as F

from demosaic.ca_optics import optical_blur
from demosaic.cfa import PATTERNS, color_indices, mosaic


def intervention(
    canvas, size, generator, noise, *, independent_color=False, lens=None, metadata=None
):
    batch = len(canvas)
    device = canvas.device

    def draw(*dims):
        return torch.rand((batch, *dims), device=device, generator=generator)

    a = (torch.arange(2 * size, device=device) + 0.5) * 0.5 - size / 2
    y, x = torch.meshgrid(a, a, indexing="ij")
    theta = draw(1, 1) * torch.pi
    u = x * theta.cos() + y * theta.sin() - (draw(1, 1) - 0.5) * size * 0.4
    v = -x * theta.sin() + y * theta.cos()
    shape = (draw(1, 1) * 4).long()
    phase = 2 * torch.pi * draw(1, 1)
    boundary = size * 0.055 * (v * 0.028 + phase).sin()
    mask = torch.where(
        shape == 0,
        u < boundary,
        torch.where(
            shape == 1,
            (u - boundary).abs() > 4 + draw(1, 1) * size * 0.2,
            torch.where(
                shape == 2,
                (u / (10 + 0.24 * size * draw(1, 1))).square()
                + (v / (8 + 0.22 * size * draw(1, 1))).square()
                > 1,
                torch.ones_like(u, dtype=torch.bool),
            ),
        ),
    )
    orientation = draw(1, 1) * torch.pi

    def strands(angle):
        pitch = 5.5 + 14 * draw(1, 1)
        pos = x * angle.cos() + y * angle.sin() + (draw(1, 1) - 0.5) * 0.0004 * x * y
        phase = pos / pitch + draw(1, 1)
        dist = (phase - phase.round()) * pitch
        width = 0.5 + draw(1, 1) * 0.85
        wire = (-0.5 * (dist / width).square()).exp() - 2.5066 * width / pitch
        return torch.where(draw(1, 1) > 0.35, wire, 0.55 * (2 * torch.pi * phase).cos())

    level = 2 ** (-9.0 + draw(1, 1, 1) * 4.5)
    tint = 0.5 + draw(3, 1, 1) * 0.85
    photo = F.interpolate(
        canvas.permute(0, 3, 1, 2).float() / 65535,
        size=(2 * size, 2 * size),
        mode="bilinear",
        align_corners=False,
    )
    photo = (photo / (0.1 + photo.mean((-2, -1), keepdim=True))).clamp(max=4)
    base = level * tint * (0.85 + 0.28 * photo * (draw(1, 1, 1) > 0.5))
    other = strands(orientation + 0.65 + 1.9 * draw(1, 1))
    base = base + level * tint * (0.15 + 0.7 * draw(1, 1, 1)) * other[:, None] * (
        draw(1, 1, 1) > 0.35
    )
    base = base + level * tint * (u > boundary)[:, None] * (draw(1, 1, 1) - 0.4) * (
        draw(1, 1, 1) > 0.72
    )
    carrier = strands(orientation)[:, None]
    changed = level * tint * (0.45 + 1.1 * draw(3, 1, 1)) * (0.14 + 0.85 * draw(1, 1, 1))
    if independent_color:
        mode = draw(1, 1, 1)
        channel = torch.randint(3, (batch,), device=device, generator=generator)
        one = F.one_hot(channel, num_classes=3)[:, :, None, None]
        opponent = 2 * draw(3, 1, 1) - 1
        ratio = torch.where(mode < 0.26, one, torch.where(mode < 0.44, opponent, 1))
        changed = changed * ratio
    fine = torch.cat((base.clamp_min(0), (base + changed * carrier * mask[:, None]).clamp_min(0)))
    target = F.avg_pool2d(fine, 2)
    sigma = (0.25 + 1.2 * draw(1)) * (0.85 + 0.3 * draw(3))
    if metadata is not None:
        metadata["sigma"] = torch.cat((sigma, sigma))
    light = optical_blur(fine, torch.cat((sigma, sigma)))
    observed = F.avg_pool2d(light if lens is None else lens(light), 2)
    colors = torch.stack([color_indices(p, device=device) for p in PATTERNS])[
        torch.randint(4, (batch,), device=device, generator=generator)
    ]
    colors = torch.cat((colors, colors))
    low, high = mosaic(observed, colors).chunk(2)
    shot, read = noise
    shared_intensity = torch.minimum(low, high).clamp_min(0)
    shared = (
        torch.poisson(shared_intensity / shot, generator=generator) * shot
        + torch.randn(low.shape, device=device, generator=generator) * read**0.5
    )
    raw = torch.cat(
        [
            shared
            + torch.poisson((m - shared_intensity).clamp_min(0) / shot, generator=generator) * shot
            for m in (low, high)
        ]
    )
    wb = low.new_tensor([1.6, 1, 1.7]).expand(2 * batch, -1)
    matrix = torch.eye(3, device=device)[None].expand(2 * batch, -1, -1)
    return raw, colors, wb, matrix, target, F.avg_pool2d(mask[:, None].float(), 2)
