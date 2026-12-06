"""Per-phase interpolation and lens displacement on the full visible detector grid."""

import torch
from torch.nn import functional as F

from .cfa import pack, unpack


def measured_color_flow(z, colors, noise):
    """Local differential registration of red/blue against physically adjacent green sites.

    z contains the four signed GAT phases. The two-dimensional least-squares solve
    uses native-pixel derivatives, local gain normalization and structure-dependent
    damping. A flat, uncorrelated or noise-dominated patch supplies little motion.
    """

    def smooth(x, k):
        x = F.avg_pool2d(x, (1, k), 1, (0, k // 2), count_include_pad=False)
        return F.avg_pool2d(x, (k, 1), 1, (k // 2, 0), count_include_pad=False)

    def pool(x):
        return F.avg_pool2d(x, 23, 8, 11, count_include_pad=False)

    def red_blue(phases):
        return torch.stack([(phases * (colors == i)[:, :, None, None]).sum(1) for i in (0, 2)], 1)

    with torch.autocast(z.device.type, enabled=False):
        green = unpack(z.float() * (colors == 1)[:, :, None, None])
        cross = z.new_tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]).reshape(1, 1, 3, 3) * 0.25
        guide = red_blue(pack(F.conv2d(F.pad(green, (1, 1, 1, 1), mode="reflect"), cross)))
        measured = red_blue(z)
        guide = guide - smooth(guide, 11)
        measured = measured - smooth(measured, 11)
        noise = torch.as_tensor(noise, device=z.device).reshape(-1, 1, 1, 1)
        g = guide / (smooth(guide.abs(), 13) + 0.002 + 0.65 * noise)
        c = measured / (smooth(measured.abs(), 13) + 0.002 + 0.90 * noise)
        common = F.pad(smooth((g + c) * 0.5, 3), (1, 1, 1, 1), mode="replicate")
        gx = (common[:, :, 1:-1, 2:] - common[:, :, 1:-1, :-2]) * 0.25
        gy = (common[:, :, 2:, 1:-1] - common[:, :, :-2, 1:-1]) * 0.25
        error = smooth(g - c, 3)
        xx, xy, yy, ux, uy = map(pool, (gx * gx, gx * gy, gy * gy, gx * error, gy * error))
        ridge = 0.0015 + 0.12 * (xx + yy)
        det = ((xx + ridge) * (yy + ridge) - xy.square()).clamp_min(1e-10)
        dx = ((yy + ridge) * ux - xy * uy) / det
        dy = ((xx + ridge) * uy - xy * ux) / det
        power = pool(guide.square())
        coherence = pool(g * c) / (pool(g.square()) * pool(c.square()) + 1e-8).sqrt()
        confidence = power / (power + (0.9 * noise).square() + 1e-6) * coherence.clamp(0, 1)
        field = torch.stack((dx, dy), 2).clamp(-4, 4) * confidence[:, :, None]
        h, w = z.shape[-2:]
        return F.interpolate(
            field.flatten(1, 2), (2 * h, 2 * w), mode="bilinear", align_corners=False
        )


def rectified_phases(packed, colors, offsets, *, guide=None):
    """Resample each phase on its own lattice using the full sensor displacement field."""
    if offsets is None:
        return packed
    b, _, h, w = packed.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=packed.device), torch.arange(w, device=packed.device), indexing="ij"
    )
    phase = torch.arange(4, device=packed.device)
    red_x, red_y, blue_x, blue_y = offsets.unbind(1)

    def phase_field(red, blue):
        r, b = [F.pixel_unshuffle(a[:, None], 2) for a in (red, blue)]
        return r * (colors == 0)[:, :, None, None] + b * (colors == 2)[:, :, None, None]

    dx, dy = phase_field(red_x, blue_x), phase_field(red_y, blue_y)
    grid = torch.stack(((2 * xx + 1 + dx) / w - 1, (2 * yy + 1 + dy) / h - 1), -1)
    samples = packed.reshape(b * 4, 1, h, w)
    if guide is not None:
        detector, reference, coefficient = guide
        samples = torch.cat((samples, detector.reshape_as(samples)), 1)
    sampled = F.grid_sample(
        samples,
        grid.reshape(b * 4, h, w, 2),
        mode="bicubic",
        padding_mode="border",
        align_corners=False,
    )
    value = sampled[:, 0].reshape_as(packed)
    if guide is not None:
        value = value + coefficient * (reference - sampled[:, 1].reshape_as(packed))
        # Eliminate grid rounding at stationary sites while retaining the derivative
        # of interpolation with respect to an initially zero lens estimate.
        value = value + torch.where((dx == 0) & (dy == 0), (packed - value).detach(), 0)
    return torch.where(colors[:, phase, None, None] == 1, packed, value)


def tile_offsets(tiles, positions, shape, profile):
    """Evaluate two radial tables at absolute sensor positions directly on the device."""
    h, w = shape
    rows, columns = [
        torch.arange(2 * length, device=tiles.device, dtype=torch.float32)
        for length in tiles.shape[-2:]
    ]
    origin = torch.as_tensor(positions, device=tiles.device)
    y = rows[None, :, None] + origin[:, 0, None, None] - h / 2
    x = columns[None, None, :] + origin[:, 1, None, None] - w / 2
    radius = torch.sqrt(x.square() + y.square()) / ((h * h + w * w) ** 0.5 / 2)
    knots = tiles.new_tensor(profile.radii)
    i = torch.searchsorted(knots, radius).clamp(1, len(knots) - 1)
    t = ((radius - knots[i - 1]) / (knots[i] - knots[i - 1])).clamp(0, 1)
    maps = []
    for values in (profile.red, profile.blue):
        k = tiles.new_tensor(values)
        scale = torch.lerp(k[i - 1], k[i], t)
        maps.extend((scale * x, scale * y))
    if hasattr(profile, "residuals"):
        distances = torch.sqrt(x.square() + y.square()).clamp_min(1e-12)
        r = tiles.new_tensor(profile.knots)
        j = torch.searchsorted(r, radius).clamp(1, len(r) - 1)
        a = ((radius - r[j - 1]) / (r[j] - r[j - 1])).clamp(0, 1)
        for c, values in enumerate(profile.residuals):
            v = tiles.new_tensor(values)
            shift = torch.lerp(v[j - 1], v[j], a) / distances
            maps[2 * c] = maps[2 * c] + shift * x + profile.translations[c][0]
            maps[2 * c + 1] = maps[2 * c + 1] + shift * y + profile.translations[c][1]
    return torch.stack(maps, 1)
