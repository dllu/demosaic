import numpy as np
import pytest

from demosaic.cfa import PATTERNS

pytest.importorskip("scipy")
from demosaic.scene_plane import _fit_window, detail_context, restore_scene_detail


@pytest.mark.parametrize("colors", PATTERNS.values())
def test_plane_uses_physical_phase_centers(colors):
    y, x = np.mgrid[:256, :256] - 127.5
    coefficients = np.array(
        [[0.04, 0.00004, -0.00007], [0.03, -0.00006, 0.00002], [0.05, 0.00013, 0.00001]]
    )
    rgb = (
        coefficients[:, 0, None, None]
        + coefficients[:, 1, None, None] * x
        + coefficients[:, 2, None, None] * y
    )
    raw = np.stack([rgb[c, p // 2 :: 2, p % 2 :: 2] for p, c in enumerate(colors)]).astype(
        "float32"
    )
    np.testing.assert_allclose(
        _fit_window(raw, colors, 0.00128, 6.5536e-6), coefficients, atol=2e-9
    )
    raw[:, 30:70] += 0.01
    assert _fit_window(raw, colors, 0.00128, 6.5536e-6) is None


def test_scene_detail_region_matches_full_including_incomplete_bayer_edge():
    colors = PATTERNS["GRBG"]
    raw = np.full((4, 257, 265), 0.023, dtype=np.float32)
    parent = np.full((3, 515, 531), 0.026, dtype=np.float32)
    parent += np.random.default_rng(421).normal(0, 0.0003, parent.shape).astype(np.float32)
    original = parent.copy()
    opts = {"shot": 0.00128, "read": 6.5536e-6, "wb": np.ones(3), "matrix": np.eye(3)}
    extent = (0, 0, 531, 515)
    full, _ = restore_scene_detail(parent, raw, colors, extent, extent, **opts)
    assert abs(full[1, 215:245, 215:245].mean() - 0.023) < 0.00004
    for box in [(159, 153, 187, 181), (391, 403, 140, 112), (530, 514, 1, 1)]:
        a, b, w, h = support = detail_context(box, parent.shape[1:])
        q, _ = restore_scene_detail(
            parent[:, b : b + h, a : a + w], raw, colors, support, box, **opts
        )
        x, y, w, h = box
        np.testing.assert_array_equal(q, full[:, y : y + h, x : x + w])
    np.testing.assert_array_equal(full[:, -1], parent[:, -1])
    np.testing.assert_array_equal(full[:, :, -1], parent[:, :, -1])
    np.testing.assert_array_equal(parent, original)


@pytest.mark.parametrize("colors", PATTERNS.values())
def test_two_weak_exterior_waves_recover_signed_local_contrast(colors):
    from demosaic.scene_carrier import refine_scene_carriers

    yy, xx = np.indices((768, 768), dtype=np.float32)
    strong = np.cos(2 * np.pi * (0.1171875 * xx + 0.07421875 * yy) + 0.8)
    weak = np.cos(2 * np.pi * (0.08984375 * xx - 0.072265625 * yy) - 0.9)
    shot, read = 0.00128, 6.5536e-6
    truth = 0.08 + 0.0025 * strong + 0.0018 * weak
    noise = np.random.default_rng(225).normal(size=truth.shape) * np.sqrt(shot * truth + read)
    raw = (truth + noise).astype(np.float32)
    phases = np.stack([raw[i // 2 :: 2, i % 2 :: 2] for i in range(4)])
    parent = np.full((3, 160, 160), 0.08, dtype=np.float32)
    args = (colors, 320, 320, shot, read, np.ones(3), np.eye(3))
    result, measured = refine_scene_carriers(parent, phases, *args)
    assert measured
    for wave in (strong, weak):
        assert np.mean((result[1] - parent[1]) * wave[320:480, 320:480]) > 0.0001
    flat, measured = refine_scene_carriers(parent, np.full_like(phases, 0.08), *args)
    assert not measured
    np.testing.assert_array_equal(flat, parent)
