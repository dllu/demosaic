"""Geometry, Bayer polarity, spectral fidelity and subset consistency of CA inference."""

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from demosaic.ca_data import radial_observation
from demosaic.ca_edges import reconstruct_region
from demosaic.ca_network import CalibratedReconstruction
from demosaic.formats import bayer_phases
from demosaic.lateral_ca import RadialCA
from demosaic.scene_data import SceneRecipe


def test_two_radial_fields_have_inverse_and_absolute_position():
    field = RadialCA((0, 0.35, 0.7, 1), (0, -0.001, 0.001, 0.002), (0, 0.001, -0.002, -0.003))
    y, x = np.mgrid[:99:7, :127:9]
    for c in (0, 1, 2):
        u, v = field.offset(x, y, (99, 127), c)
        du, dv = field.offset(x + u, y + v, (99, 127), c, inverse=True)
        np.testing.assert_allclose(du, -u, atol=2e-12)
        np.testing.assert_allclose(dv, -v, atol=2e-12)
        crop = np.s_[3:6, 2:7]
        np.testing.assert_array_equal(field.offset(x[crop], y[crop], (99, 127), c)[0], u[crop])
    assert np.max(abs(field.offset(x, y, (99, 127), 0)[0])) > 0.05


@pytest.mark.parametrize("pattern", ["RGGB", "GBRG", "BGGR", "GRBG"])
def test_forward_sensor_and_identity_target(pattern):
    field = RadialCA((0, 1), (0.002, 0.002), (-0.001, -0.001))
    size, margin = 32, 12
    shape = (2500, 4000)
    origin = (3580, 750)
    side = 2 * (size + 2 * margin)
    y, x = np.mgrid[:side, :side]
    plane = (10000 + 70 * x + 20 * y).astype(np.uint16)
    image = np.stack((plane, plane + 1200, plane + 3200), axis=-1)
    recipe = SceneRecipe(
        pattern,
        (1.0, 1.0, 1.0),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        1.0,
        0.0,
        0.0,
        0.0,
        9234,
    )
    raw, target = radial_observation(
        image, recipe, field, origin, shape, size, margin, (0.0, 0.0, 0.0)
    )
    phases = bayer_phases(pattern)
    yy, xx = np.mgrid[:size, :size]
    for phase, c in enumerate(phases):
        sl = np.s_[phase // 2 :: 2, phase % 2 :: 2]
        dx, dy = field.offset(xx + origin[0], yy + origin[1], shape, c, inverse=True)
        expected = target[c].numpy() + (140 * dx + 40 * dy) / 65535
        np.testing.assert_allclose(raw[sl], expected[sl], atol=0.51 / 65535)


def test_component_retains_constant_color_with_any_displacement():
    net = CalibratedReconstruction().eval()
    wb = torch.tensor([[1.7, 1.0, 1.5]])
    target = torch.tensor([0.14, 0.3, 0.37])
    colors = torch.tensor([bayer_phases("GBRG")])
    raw = target[colors[0]].reshape(2, 2).repeat(19, 23)[None]
    maps = torch.randn(1, 4, 38, 46) * 2
    with torch.inference_mode():
        out = net(raw, maps, colors, wb, torch.zeros(1), torch.zeros(1))
    torch.testing.assert_close(out, target[None, :, None, None].expand_as(out), atol=3e-7, rtol=0)


def test_edge_reconstruction_recovers_native_geometry_without_setting_rgb_equal():
    shape = (128, 160)
    y, x = np.mgrid[: shape[0], : shape[1]]
    field = RadialCA((0, 1), (-0.009, -0.009), (0.004, 0.004))
    origin = (0, 0)
    colors = bayer_phases("BGGR")
    low = np.array([0.021, 0.034, 0.046])
    high = np.array([0.32, 0.43, 0.52])
    from scipy.special import ndtr

    signal = []
    raw = np.empty(shape, dtype="f")
    for c in range(3):
        dx, dy = field.offset(x, y, shape, c, inverse=True)
        v = low[c] + (high[c] - low[c]) * ndtr((x + dx - 111.4 - (y + dy - 68) * 0.16) / 1.3)
        signal.append(v)
        for p in np.where(np.asarray(colors) == c)[0]:
            raw[p // 2 :: 2, p % 2 :: 2] = v[p // 2 :: 2, p % 2 :: 2]
    prior = np.stack([gaussian_filter(v, 0.3) for v in signal]).astype("f")

    def predict(roi):
        return reconstruct_region(
            raw, prior, origin, roi, "BGGR", [1] * 3, field, 1e-7, 1e-9
        ).numpy()

    full = predict((94, 47, 35, 44))
    smaller = predict((106, 62, 15, 15))
    np.testing.assert_allclose(smaller, full[:, 15:30, 12:27], atol=3e-6)
    profile = (full[:, 21] - low[:, None]) / (high - low)[:, None]
    assert np.min(profile) > -0.001 and np.max(profile) < 1.001
    assert np.max(np.ptp(profile, axis=0)) < 0.006
    assert (np.diff(profile, axis=1) > 0.60).any(axis=1).all()


def test_shaded_light_retains_continuous_intensity():
    from demosaic.ca_material import _flat_colors

    y, x = np.mgrid[-40:41, -40:41]
    radius = np.hypot(x / 12, y / 17)
    light = gaussian_filter((radius <= 1) * (1 - 0.75 * radius.clip(0, 1)), 1.55)
    dark = np.array([0.01, 0.02, 0.015])
    guide = dark[:, None, None] + np.array([0.12, 0.24, 0.16])[:, None, None] * light
    lum = np.einsum("chw,c->hw", guide, [0.2, 0.6, 0.2])
    noise = np.sqrt(0.00006 * lum)
    _, _, _, _, supported = _flat_colors(guide, lum, noise)
    assert not supported.any()


def test_unphysical_residual_preserves_only_affected_color_prior():
    from demosaic.lateral_ca import fit_radial_residual

    radii = np.linspace(0.1, 1, 50)
    nominal = RadialCA((0, 1), (0.024, 0.024), (0, 0))
    fits = [[(r, slope*r, 1) for r in radii] for slope in (1.5, 0.4)]
    corrected, record = fit_radial_residual(nominal, fits, 80, reject_incompatible=True)
    assert record["rejected_channels"] == ["red"]
    np.testing.assert_allclose(corrected.red, 0.024)
    assert corrected.blue[-1] > 0.003
