"""Dark, real photographed surfaces with known fine texture and physical occlusions."""

import torch
from unified_factorial_training import observe_material_states

from demosaic.ca_optics import optical_blur


def photographic_materials(sources, size, g, noise):
    n = len(sources) // 2
    dev = sources.device

    def draw(*dims):
        return torch.rand((n, *dims), device=dev, generator=g)

    size = min(size, min(sources.shape[1:3]) // 2)
    side = 2 * size
    y, x = [
        int(torch.randint(v - side + 1, (), device=dev, generator=g)) for v in sources.shape[1:3]
    ]
    linear = sources[:, y : y + side, x : x + side].permute(0, 3, 1, 2).float() / 65535
    wb = torch.exp2(-0.5 + 2.4 * draw(3))
    wb[:, 1] = 1
    inverse = draw(3, 3) * (0.1 + 0.2 * draw(1, 1))
    inverse += torch.diag_embed(1 - inverse.sum(2))

    def sensor(rgb, level):
        color = (inverse @ rgb.flatten(2)).reshape_as(rgb) / wb[:, :, None, None]
        return color * level / color.mean((1, 2, 3), keepdim=True).clamp_min(0.005)

    level = torch.exp2(-10 + 8.5 * draw(1, 1, 1))
    material = sensor(linear[:n], level)
    # Two prints of the same photograph have identical coarse illumination
    # and different pigment detail. Both subsequently traverse the same PSF.
    smooth = optical_blur(material, (1.2 + 3.5 * draw(1)).expand(-1, 3))
    textured = torch.lerp(smooth, material, 0.25 + 0.75 * draw(1, 1, 1))
    foreground = sensor(linear[n:], level * torch.exp2(-2 + 5 * draw(1, 1, 1)))
    axis = (torch.arange(side, device=dev) + 0.5) / 2 - size / 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    angle = torch.pi * draw(1, 1)
    normal = xx * angle.cos() + yy * angle.sin()
    tangent = yy * angle.cos() - xx * angle.sin()
    distance = (
        normal
        + size * (draw(1, 1) - 0.5)
        + size * 0.12 * (tangent / (size * 0.14) + 6 * draw(1, 1)).sin()
    )
    visible = (0.5 + distance / (0.35 + 3 * draw(1, 1))).clamp(0, 1)[:, None]
    opaque_smooth = torch.lerp(smooth, foreground, visible)
    opaque_texture = torch.lerp(textured, foreground, visible)
    return observe_material_states(
        (smooth, textured, opaque_smooth, opaque_texture),
        size,
        wb,
        inverse,
        g,
        noise,
    )
