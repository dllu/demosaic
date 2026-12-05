"""Per-phase interpolation and lens displacement on the full visible detector grid."""

import torch
from torch.nn import functional as F


def rectified_phases(packed, colors, offsets):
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
    value = F.grid_sample(
        packed.reshape(b * 4, 1, h, w),
        grid.reshape(b * 4, h, w, 2),
        mode="bicubic",
        padding_mode="border",
        align_corners=False,
    )
    return torch.where(colors[:, phase, None, None] == 1, packed, value.reshape_as(packed))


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
