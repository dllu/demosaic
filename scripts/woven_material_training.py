"""Counterfactual exposures of shaded crossing strands over a photographic background."""

import torch
from torch.nn import functional as F

from unified_factorial_training import observe_material_states


def woven_layers(scene, size, generator):
    """Render neither strand family, each alone, and both on the same subpixel grid."""
    count, device = len(scene), scene.device

    def draw(channels=1):
        return torch.rand(count, channels, 1, 1, device=device, generator=generator)

    # Integrate curved silhouettes and the light across each round wire before
    # the two-times-native lens, pixel integration, CFA and ADC in the simulator.
    side = 4 * size
    axis = (torch.arange(side, device=device) + 0.5) / 4 - size / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    depth = 1 + ((draw() - 0.5) * x + (draw() - 0.5) * y) / size * 0.40
    angle = torch.pi * draw()
    crossing_angle = angle + 0.56 + 2.02 * draw()
    wb = (2 ** (-0.5 + 2.4 * draw(3))).flatten(1)
    wb[:, 1] = 1
    matrix = 0.20 * torch.rand(count, 3, 3, device=device, generator=generator)
    matrix += torch.diag_embed(1 - matrix.sum(2))

    photo = F.interpolate(
        scene.permute(0, 3, 1, 2).float() / 65535, (side, side), mode="bilinear",
        align_corners=False, antialias=True,
    )
    photo = (matrix @ photo.flatten(2)).reshape_as(photo) / wb[:, :, None, None]
    level = torch.exp2(-10.5 + 9 * draw())
    background_color = photo.mean((-2, -1), keepdim=True).clamp_min(0.002)
    background_color /= background_color.mean(1, keepdim=True)
    background = photo * level / photo.mean((1, 2, 3), keepdim=True).clamp_min(0.005)
    background = torch.lerp(level * background_color, background, 0.15 + 0.85 * draw())
    metal = level * background_color * torch.exp2(-1.7 + 4 * draw())
    tint = (matrix @ draw(3).flatten(2)).unsqueeze(-1) / wb[:, :, None, None]
    metal *= torch.lerp(torch.ones_like(tint), tint / tint.mean(1, keepdim=True), draw().square())
    light = torch.pi * 2 * draw()
    inclination = 0.15 + 0.75 * draw()

    def family(theta):
        pitch = torch.exp2(2 + 2.7 * draw())
        tangent = (y * theta.cos() - x * theta.sin()) / depth
        normal = (x * theta.cos() + y * theta.sin()) / depth
        curvature = 0.16 * pitch * draw() * (tangent / (9 + 48 * draw()) + 6 * draw()).sin()
        coordinate = (normal + curvature) / pitch + draw()
        radius = pitch * (0.035 + 0.11 * draw())
        radial = (coordinate - coordinate.round()) * pitch / radius
        coverage = (radial.abs() < 1).float()
        side_normal = radial.clamp(-1, 1)
        front_normal = (1 - side_normal.square()).clamp_min(0).sqrt()
        illumination = (
            side_normal * (theta - light).cos() * inclination
            + front_normal * (1 - inclination.square()).sqrt()
        ).clamp_min(0)
        color = metal * (0.23 + 0.82 * illumination + 0.26 * illumination.pow(8))
        edge = torch.pi * draw()
        distance = x * edge.cos() + y * edge.sin() + (draw() - 0.5) * size
        visibility = torch.where(draw() < 0.36, 1.0, (distance > 0).float())
        return coordinate, color, coverage * visibility, coverage

    u, color_u, alpha_u, silhouette_u = family(angle)
    v, color_v, alpha_v, silhouette_v = family(crossing_angle)
    # A fixed depth ordering per crossing changes the visible strand only in
    # the overlap. It is identical in all four counterfactual acquisitions.
    u_on_top = (u.round() + v.round()).remainder(2) == 0
    image_u = torch.lerp(background, color_u, alpha_u)
    image_v = torch.lerp(background, color_v, alpha_v)
    crossed = torch.where(
        u_on_top, torch.lerp(image_v, color_u, alpha_u), torch.lerp(image_u, color_v, alpha_v)
    )
    images = [F.avg_pool2d(image, 2) for image in (background, image_u, image_v, crossed)]
    templates = [F.avg_pool2d(mask, 2) for mask in (silhouette_u, silhouette_v)]
    return images, templates, wb, matrix


def woven_materials(scene, size, generator, noise):
    images, templates, wb, matrix = woven_layers(scene, size, generator)
    return observe_material_states(images, size, wb, matrix, generator, noise, templates)
