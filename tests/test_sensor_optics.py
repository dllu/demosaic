"""Geometry, censored observations and radiometry of the original-CFA optical inverse."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from demosaic.ca_optics import field_blur
from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.lateral_ca import RadialCA
from demosaic.optical_calibration import DecenteredCA, anchored_noise, fit_decentered
from demosaic.sensor_optics import DetectorGrid, censored_normal_loss, rectified_validity
from demosaic.spectral_ca import tile_offsets


@pytest.mark.parametrize("pattern", PATTERNS)
def test_sensor_forward_transpose_and_phase_sites(pattern):
    gen = torch.Generator().manual_seed(321)
    colors = color_indices(pattern)[None]
    rgb = torch.randn(1, 3, 14, 22, generator=gen)
    y = torch.randn(1, 4, 7, 11, generator=gen)
    zero = DetectorGrid(y, colors, None)
    torch.testing.assert_close(zero.project(rgb), mosaic(rgb, colors), rtol=0, atol=0)
    yy, xx = torch.meshgrid(torch.arange(14), torch.arange(22), indexing="ij")
    field = torch.stack((xx * 0.01 + 0.21, yy * 0.02 - 0.38, yy * 0.02 + 0.46, -xx * 0.02 - 0.17))[
        None
    ]
    a = DetectorGrid(y, colors, field)
    torch.testing.assert_close(
        (rgb * a.adjoint(y)).sum(), (a.project(rgb) * y).sum(), rtol=2e-5, atol=3e-5
    )
    torch.testing.assert_close(
        a.project(rgb)[:, colors[0] == 1], mosaic(rgb, colors)[:, colors[0] == 1], rtol=0, atol=0
    )


def test_saturated_phase_uses_each_nonzero_bicubic_tap():
    raw = torch.zeros(1, 4, 12, 16)
    raw[0, :, 5, 7] = 1
    colors = color_indices("RGGB")[None]
    offsets = torch.zeros(1, 4, 24, 32)
    torch.testing.assert_close(rectified_validity(raw, colors, offsets), raw < 0.985)
    offsets[:, 0] = 2.0
    offsets[:, 2] = 0.6
    valid = rectified_validity(raw, colors, offsets)
    assert (~valid[0, 0]).sum() == 1 and not valid[0, 0, 5, 6]
    assert (~valid[0, 3]).sum() == 4 and not valid[0, 3, 5, 5:9].any()
    torch.testing.assert_close(valid[:, 1:3], raw[:, 1:3] < 0.985)
    vals = torch.tensor([0.8, 1.0, 1.2], requires_grad=True)
    loss = censored_normal_loss(vals, torch.ones(3), torch.full((3,), 0.002))
    assert loss[0] > loss[1] > loss[2]
    assert (torch.autograd.grad(loss.sum(), vals)[0] < 0).all()


def test_field_kernel_conserves_constant_radiance_and_has_chromatic_shape():
    gen = torch.Generator().manual_seed(14)
    rgb = torch.ones(1, 3, 35, 47)
    sigma = torch.tensor([[0.42, 0.68, 0.81]])
    direction = torch.tensor([[0.6, 0.8]])
    torch.testing.assert_close(field_blur(rgb, sigma, direction, gen), rgb, atol=8e-6, rtol=0)
    rgb.zero_()
    rgb[:, :, 17, 22] = 1
    psf = field_blur(rgb, sigma, direction, gen)
    torch.testing.assert_close(psf.sum((2, 3)), torch.ones(1, 3), atol=4e-6, rtol=0)
    assert (psf >= 0).all() and psf[0, 0].max() > psf[0, 2].max()


def test_translation_spline_field_is_bounded_and_matches_absolute_device_grid():
    identity = RadialCA((0, 1), (0, 0), (0, 0))
    shape = (160, 240)
    rng = np.random.default_rng(217)
    xy = rng.uniform([68, 35], [175, 125], (200, 2))
    d = xy - np.array([120, 80])
    rows = np.column_stack((xy, np.array([0.75, -0.48]) + 0.004 * d, np.ones((200, 2)))).tolist()
    f = fit_decentered(identity, [rows, rows], shape)
    assert isinstance(f, DecenteredCA)
    np.testing.assert_allclose(f.translations[0], [0.75, -0.48], atol=0.03)
    xx, yy = np.meshgrid(np.arange(17, 43), np.arange(14, 32))
    base = f.offset(xx, yy, shape, 0)
    inv = f.offset(xx + base[0], yy + base[1], shape, 0, inverse=True)
    np.testing.assert_allclose(np.array(base) + inv, 0, atol=2e-6)
    device = tile_offsets(torch.zeros(1, 4, 9, 13), [(14, 17)], shape, f)
    np.testing.assert_allclose(device[0, :2], base, atol=3e-6)
    assert abs(f.residuals[0][-1] - f.residuals[0][-2]) < 1e-9


def test_dark_noise_scales_only_when_one_point_is_supported():
    est = SimpleNamespace(
        reason="insufficient_intensity_span",
        accepted_patches=96,
        reference_intensity=0.01,
        reference_variance=5e-6,
        bins=list(range(12)),
    )
    s, r = anchored_noise(est, 0.001, 1e-5)
    assert 5e-6 < s * 0.01 + r < 2e-5 and s / r == pytest.approx(100)
    est.reason = "unstable_fit"
    assert anchored_noise(est, 0.001, 1e-5) == (0.001, 1e-5)


def test_dng_common_warp_cancels_and_channel_scale_is_relative_to_green():
    import struct

    from demosaic.optical_calibration import dng_radial_opcode

    planes = np.array(
        [
            [1.001, -0.05, 0.012, 0, 0, 0],
            [1, -0.05, 0.010, 0, 0, 0],
            [0.999, -0.048, 0.009, 0, 0, 0],
        ]
    )

    def encode(v):
        return struct.pack(">6I20d", 1, 1, 0x1030000, 0, 164, 3, *v.ravel(), 0.5, 0.5)

    common = dng_radial_opcode(encode(np.tile(planes[1], (3, 1))))
    assert np.max(np.abs([common.red, common.blue])) == 0
    field = dng_radial_opcode(encode(planes))
    t = np.arange(1, 100) / 100
    s = np.polynomial.polynomial.polyval(t * t, planes[:, :4].T)
    for c, vals in ((0, field.red), (2, field.blue)):
        np.testing.assert_allclose(
            np.interp(t * s[1], field.radii, vals), s[c] / s[1] - 1, atol=3e-7
        )
    planes[2, 5] = 0.1
    with pytest.raises(ValueError, match="Tangential"):
        dng_radial_opcode(encode(planes))


def test_detector_grid_inverts_a_position_dependent_color_displacement():
    h, w = 18, 28
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    colors = color_indices("GRBG")[None]
    yy, xx = yy.float(), xx.float()
    raw = torch.zeros(1, 4, h // 2, w // 2)
    field = torch.stack(
        (xx * 0.012 + 0.24, yy * 0.008 + 0.17, -xx * 0.009 - 0.15, yy * 0.006 + 0.31)
    )[None]
    image = torch.stack((2 * xx - 3 * yy, xx + yy, xx + 4 * yy))[None]
    result = DetectorGrid(raw, colors, field).project(image)[0]
    target = torch.stack(
        (
            2 * (xx - 0.24) / 1.012 - 3 * (yy - 0.17) / 1.008,
            xx + yy,
            (xx + 0.15) / 0.991 + 4 * (yy - 0.31) / 1.006,
        )
    )[None]
    torch.testing.assert_close(
        result[:, 2:-2, 2:-2], mosaic(target, colors)[0, :, 2:-2, 2:-2], atol=0.0002, rtol=0
    )


@pytest.mark.parametrize("pattern", PATTERNS)
def test_guided_interpolation_preserves_stationary_sites_and_color_sign(pattern):
    from demosaic.bayer_geometry import rectified_phases
    from demosaic.sensor_optics import guided_phase_rectification

    colors = color_indices(pattern)[None]
    y, x = torch.meshgrid(torch.arange(38), torch.arange(62), indexing="ij")
    phase = (0.55 * x + 0.33 * y).float()
    sine = phase.sin()
    field = torch.zeros(1, 4, *sine.shape)
    field[:, 0] = 0.8
    field[:, 2] = -0.8
    noise = torch.tensor(0.008)
    for sign in (1.0, -1.0, 0.0):
        image = torch.stack((0.6 + sign * sine / 4, 0.4 + sine / 4, 0.5 - sign * sine / 4))[None]
        raw = mosaic(image, colors)
        for offsets in (field * 0, field):
            grid = DetectorGrid(raw, colors, offsets)
            # Sample the continuous sinusoid at the displaced sites. This gives
            # an independent reference for subpixel phase and preserves its sign.
            dx = offsets[0, 0] * 0.55
            db = offsets[0, 2] * 0.55
            detector = torch.stack(
                (
                    0.6 + sign * (phase - dx).sin() / 4,
                    image[0, 1],
                    0.5 - sign * (phase - db).sin() / 4,
                )
            )[None]
            readings = mosaic(detector, colors).requires_grad_(True)
            pred = guided_phase_rectification(readings, colors, offsets, noise, grid)
            if offsets is not field:
                torch.testing.assert_close(pred, readings, rtol=0, atol=0)
                continue
            green = colors[0] == 1
            torch.testing.assert_close(pred[:, green], readings[:, green], rtol=0, atol=0)
            base = rectified_phases(readings, colors, field)
            if sign:
                inner = (..., slice(5, -5), slice(5, -5))
                assert (pred - raw)[inner].square().mean() < (base - raw)[inner].square().mean()
            else:
                torch.testing.assert_close(pred[:, ~green], base[:, ~green], atol=3e-6, rtol=0)
            assert torch.isfinite(torch.autograd.grad(pred.sum(), readings)[0]).all()


def test_saturated_green_suppresses_guidance_on_both_displaced_colors():
    from demosaic.bayer_geometry import rectified_phases
    from demosaic.sensor_optics import guided_phase_rectification

    colors = color_indices("RGGB")[None]
    y, x = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
    light = (0.33 * x + 0.31 * y).sin()[None, None] * 0.2 + 0.6
    raw = mosaic(light.expand(-1, 3, -1, -1), colors)
    field = torch.full((1, 4, 48, 48), 0.8)
    grid = DetectorGrid(raw, colors, field)
    clipped = torch.zeros_like(raw, dtype=torch.bool)
    clipped[:, 1, 9:13, 9:13] = True
    fixed = guided_phase_rectification(
        raw, colors, field, torch.tensor(0.008), grid, clipped=clipped
    )
    base = rectified_phases(raw, colors, field)
    torch.testing.assert_close(fixed[..., 9:13, 9:13], base[..., 9:13, 9:13], atol=1.0e-6, rtol=0)
    assert (fixed[..., -3:, -3:] - base[..., -3:, -3:]).abs().max() > 1.0e-4
