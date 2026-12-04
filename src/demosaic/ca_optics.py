"""Batched incoherent color-plane optics and finite-area Bayer sensor simulator."""

import torch
from torch.nn import functional as F

from .cfa import PATTERNS


def optical_blur(image, sigma):
    """Normalized separable Gaussian PSF per exposure and channel, on the 2x grid."""
    batch, channels, h, w = image.shape
    half = 12
    axis = torch.arange(-half, half + 1, device=image.device)
    kernel = (-0.5 * (axis[None] / (2 * sigma.reshape(-1, 1)).clamp_min(0.025)) ** 2).softmax(1)
    planes = image.reshape(1, batch * channels, h, w)
    planes = F.conv2d(
        F.pad(planes, (half, half, 0, 0), mode="replicate"),
        kernel[:, None, None, :],
        groups=batch * channels,
    )
    planes = F.conv2d(
        F.pad(planes, (0, 0, half, half), mode="replicate"),
        kernel[:, None, :, None],
        groups=batch * channels,
    )
    return planes.reshape(batch, channels, h, w)


def field_blur(image, sigma, direction, generator):
    """Incoherent, finite-support field PSF on the twice-sampled radiance plane."""
    batch, colors, h, w = image.shape
    device = image.device

    def draw():
        return torch.rand((batch, 1, 1, 1), device=device, generator=generator)

    axis = torch.arange(-12, 13, device=device) * 0.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    direction = F.normalize(direction, dim=1).reshape(batch, 2, 1, 1)
    u = direction[:, :1] * x + direction[:, 1:] * y
    v = -direction[:, 1:] * x + direction[:, :1] * y
    stretch = 1 + draw() * 0.85
    radius = sigma[:, :, None, None].clamp_min(0.04)

    def gaussian(shift, radial, tangent):
        kernel = (-0.5 * (((u - shift) / radial).square() + (v / tangent).square())).exp()
        return kernel / kernel.sum((-1, -2), keepdim=True).clamp_min(1e-12)

    core = gaussian(0, radius * stretch, radius / stretch)
    tail = gaussian(radius * (1 + draw()), radius * (1.4 + draw()), radius * (1 + draw()))
    kernel = torch.lerp(core, tail, 0.18 * draw())
    # A finite sampled Airy component and broad chromatic skirt model both
    # wavelength dependence and low-amplitude halos around over-range lights.
    z = 1.62 * (x.square() + y.square()).sqrt() / radius
    airy = torch.where(z == 0, 1.0, 2 * torch.special.bessel_j1(z) / z.clamp_min(1e-8)).square()
    airy = airy / airy.sum((-1, -2), keepdim=True)
    kernel = torch.lerp(kernel, airy, draw() * 0.30)
    halo = gaussian(0, 2.9 * radius + 0.4, 2.9 * radius + 0.4)
    kernel = torch.lerp(
        kernel, halo, draw() * 0.035 * image.new_tensor([0.7, 0.12, 1.0])[None, :, None, None]
    )
    val = F.conv2d(
        F.pad(image.reshape(1, batch * colors, h, w), (12, 12, 12, 12), mode="replicate"),
        kernel.reshape(batch * colors, 1, 25, 25),
        groups=batch * colors,
    )
    return val.reshape_as(image)


def displacement(u, v, half_diagonal, coeff, inverse=False):
    """Radial lookup with r and r³ terms. u,v are relative to the optical center."""
    radius2 = (u.square() + v.square()) / half_diagonal.square()
    a, b = (coeff[:, :, i, None, None] / half_diagonal for i in range(2))
    if inverse:
        # r_detector = r_green (1 + a + b r_green²) in normalized units.
        scale = 1 / (1 + a + b * radius2)
        for _ in range(2):
            scale -= (scale * (1 + a + b * radius2 * scale.square()) - 1) / (
                1 + a + 3 * b * radius2 * scale.square()
            )
        scale = scale - 1
    else:
        scale = a + b * radius2
    return u * scale, v * scale


@torch.no_grad()
def observe(
    canvas,
    generator,
    size=64,
    *,
    metadata=None,
    target_sigma_subtract=0.0,
    noise_profile=None,
    ideal_lens=False,
    target_headroom=False,
    exposure_stops=(-3, 2),
    native_sampling=False,
    complex_lens=False,
):
    """Input HWC uint16 linear sRGB; return mosaic, geometry, camera and aligned sensor target."""
    device = canvas.device
    if native_sampling:
        if not ideal_lens:
            raise ValueError("Native source pixels require an ideal lens")
        canvas = canvas.repeat_interleave(2, 1).repeat_interleave(2, 2)
    batch, high, width, channels = canvas.shape
    if high != width or channels != 3 or high < 2 * size + 44 or size % 8:
        raise ValueError("Expected a square 2x linear RGB canvas with an optical guard border")

    def draw(*dims):
        return torch.rand((batch, *dims), device=device, generator=generator)

    def integer(lo, hi, *dims):
        return torch.randint(lo, hi, (batch, *dims), device=device, generator=generator)

    camera = draw(3, 3) * torch.tensor(
        [[0, 0.45, 0.19], [0.18, 0, 0.35], [0.12, 0.40, 0]], device=device
    )
    camera = camera + torch.diag_embed(1 - camera.sum(2))
    wb = 2 ** (draw(3) * 2.5 - 0.6)
    wb[:, 1] = 1
    lo, hi = exposure_stops
    exposure = 2 ** (draw(1, 1, 1) * (hi - lo) + lo)
    scene = canvas.permute(0, 3, 1, 2).float() / 65535
    radiance = (camera @ scene.flatten(2)).reshape_as(scene) * exposure / wb[:, :, None, None]

    # Target is an aligned, finite-aperture exposure. An achromatic optical
    # floor can be reduced in the target. Excess blur belongs to the observed lens.
    floor = draw(1) * 0.45
    extra = (draw(1) ** 1.25) * 1.6 * (0.65 + 0.7 * draw(3))
    extra *= draw(1) > 0.16
    if ideal_lens:
        floor.zero_()
        extra.zero_()
    sigma = (floor.square() + extra.square()).sqrt()
    lens = None if complex_lens else optical_blur(radiance, sigma)
    target_sigma = (floor - target_sigma_subtract).clamp_min(0)
    target_planes = optical_blur(radiance, target_sigma.expand(-1, 3))
    sensor_hw = torch.tensor([[4000, 6000], [6336, 9504], [8746, 11662]], device=device)[
        integer(0, 3)
    ]
    center = sensor_hw.flip(1).float() / 2
    origin = (draw(2) * (2 * center - size) / 2).floor() * 2
    if complex_lens:
        lens = field_blur(radiance, sigma, origin + size / 2 - center, generator)
    delta = (origin - center)[:, :, None, None]
    diag = center.norm(dim=1)[:, None, None, None]
    coeff = (draw(2, 2) * 2 - 1) * torch.tensor([3.6, 1.8], device=device)
    coeff *= draw(1, 1) > 0.15
    if ideal_lens:
        coeff.zero_()
    supplied = coeff * (0.80 + 0.4 * draw(2, 1))
    # Transform subpixel centers first, then integrate four quadrature samples.
    axis = (torch.arange(2 * size, device=device) + 0.5) * 0.5 - 0.5
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    dx, dy = displacement(xx + delta[:, :1], yy + delta[:, 1:], diag, coeff, inverse=True)
    zero = torch.zeros_like(dx[:, 0])
    dx = torch.stack((dx[:, 0], zero, dx[:, 1]), 1)
    dy = torch.stack((dy[:, 0], zero, dy[:, 1]), 1)
    start = integer(22, high - 2 * size - 21, 2)[:, :, None, None]
    if native_sampling:
        start = (start // 2) * 2
    sy, sx = torch.meshgrid(
        torch.arange(size * 2, device=device), torch.arange(size * 2, device=device), indexing="ij"
    )
    sx, sy = sx + start[:, :1], sy + start[:, 1:]
    grid = torch.stack(((sx + 0.5 + 2 * dx) * 2 / high - 1, (sy + 0.5 + 2 * dy) * 2 / high - 1), -1)
    obs = F.grid_sample(
        lens.reshape(-1, 1, high, high),
        grid.reshape(-1, size * 2, size * 2, 2),
        align_corners=False,
        padding_mode="border",
    ).reshape(batch, 3, 2 * size, 2 * size)
    rows = torch.arange(batch, device=device)[:, None, None]
    target = target_planes.permute(0, 2, 3, 1)[rows, sy[:, 0], sx[:, 0]].permute(0, 3, 1, 2)
    target = F.avg_pool2d(target, 2)
    if not target_headroom:
        target = target.clamp(0, 1)
    obs = F.avg_pool2d(obs, 2)
    phases = torch.tensor([["RGB".index(c) for c in p] for p in PATTERNS], device=device)[
        integer(0, 4)
    ]
    sites = phases.reshape(batch, 2, 2).repeat(1, size // 2, size // 2)
    clean = obs.gather(1, sites[:, None])[:, 0].clamp_min(0)
    capacity = (3 + 3 * draw()) ** 2 * (1400 + 1000 * draw()) / 2 ** (-1 + 8 * draw())
    shot = 1 / capacity
    read = ((0.7 + 4.3 * draw()) / capacity) ** 2
    quiet = draw() < 0.09
    shot, read = shot.masked_fill(quiet, 0), read.masked_fill(quiet, 0)
    if noise_profile is not None:
        shot, read = (torch.full_like(shot, v) for v in noise_profile)
        quiet = shot == 0
    signal = (
        torch.poisson(clean / shot[:, None, None].clamp_min(1e-10), generator=generator)
        * shot[:, None, None]
    )
    signal = torch.where(quiet[:, None, None], clean, signal)
    signal += (
        torch.randn(signal.shape, device=device, generator=generator) * read.sqrt()[:, None, None]
    )
    black = 0.002 + 0.06 * draw(1, 1)
    levels = 2.0 ** (2 * integer(6, 9, 1, 1)) - 1
    raw = (((signal * (1 - black) + black).clamp(0, 1) * levels).round() / levels - black) / (
        1 - black
    )
    ay, ax = torch.meshgrid(
        torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij"
    )
    dx, dy = displacement(ax + delta[:, :1], ay + delta[:, 1:], diag, supplied)
    maps = torch.stack((dx[:, 0], dy[:, 0], dx[:, 1], dy[:, 1]), 1)
    if metadata is not None:
        metadata.update(
            camera_inverse=camera,
            exposure=exposure,
            sensor_hw=sensor_hw,
            origin_xy=origin,
            coefficients=coeff,
            supplied_coefficients=supplied,
            sensor_sigma=sigma,
            target_sigma=target_sigma,
            subpixel_origin_xy=start,
            adc_levels=levels,
            black=black,
        )
    return raw, maps, phases, wb, shot, read, target
