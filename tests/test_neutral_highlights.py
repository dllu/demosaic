import numpy as np
import pytest
import torch
import torch.nn.functional as F

from demosaic.cfa import unpack
from demosaic.highlights import neutral_highlights
from demosaic.inference import restore_tiled


class BrightPrediction(torch.nn.Module):
    def forward(self, packed, variance, colors, wb, matrix):
        raw = unpack(packed)
        return torch.cat((1.3 + raw, 0.6 + 0.8 * raw, 2 * raw + packed.mean()), dim=1)


@pytest.mark.parametrize("shape", [(139, 95), (32, 42), (2, 3)])
def test_full_frame_highlights_match_cell_centered_reference(shape):
    h, w = shape
    rng = np.random.default_rng(432)
    raw = rng.uniform(0.95, 1.02, shape).astype(np.float32)
    gains = np.array([1.2, 1.0, 1.7], dtype=np.float32)
    matrix = np.array([[1.2, -0.2, 0], [0, 1, 0], [0.1, 0.1, 0.8]], dtype=np.float32)
    opts = {
        "shot": 0.00008,
        "read": 2.56e-8,
        "tile": 32,
        "overlap": 8,
        "device": "cpu",
        "wb": gains,
        "matrix": matrix,
    }
    base, _ = restore_tiled(BrightPrediction(), raw, [1, 0, 2, 1], **opts)
    actual, stats = restore_tiled(
        BrightPrediction(), raw, [1, 0, 2, 1], neutral_highlights=True, **opts
    )
    cells = (
        torch.from_numpy(raw[: h // 2 * 2, : w // 2 * 2]).reshape(h // 2, 2, w // 2, 2).amin((1, 3))
    )
    alpha = ((cells - 0.96) / 0.035).clamp(0, 1)
    weight = F.interpolate(alpha[None, None], scale_factor=2, mode="bilinear", align_corners=False)
    weight = 0.5 * F.pad(weight, (0, w % 2, 0, h % 2), mode="replicate")[0]
    transform = torch.from_numpy(matrix * gains)
    display = torch.einsum("ij,jhw->ihw", transform, base)
    bright = display.amin(0) > 1
    ramp = ((display.amin(0) - 1) / (2 ** (1 / 8) - 1)).clamp(0, 1)
    delta = (display.amax(0) - display) * weight * ramp
    expected = base + torch.einsum("ij,jhw->ihw", torch.linalg.inv(transform), delta)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert stats["neutral_highlights"]["eligible_pixels"] == int((bright & (weight[0] > 0)).sum())


def test_partial_raw_clipping_and_visible_colours_keep_original_pixels():
    raw = np.ones((8, 8), dtype=np.float32)
    raw[:4:2, ::2] = 0.94
    rgb = np.broadcast_to(np.float32([2.5, 1.9, 1.2])[:, None, None], (3, 8, 8)).copy()
    rgb[2, :, 4:] = 0.9
    old = rgb.copy()
    assert neutral_highlights(rgb, raw) > 0
    np.testing.assert_array_equal(rgb[:, :2], old[:, :2])
    np.testing.assert_array_equal(rgb[:, :, 4:], old[:, :, 4:])
    np.testing.assert_allclose(rgb[:, -1, 0], [2.5, 2.2, 1.85])
    np.testing.assert_array_equal(rgb.clip(0, 1), old.clip(0, 1))


@pytest.mark.parametrize(
    "wb,matrix", [([1, 0, 2], None), (None, np.zeros((3, 3))), (None, np.diag([1, 1, -1]))]
)
def test_impossible_camera_white_is_rejected(wb, matrix):
    with pytest.raises(ValueError):
        neutral_highlights(np.ones((3, 8, 8), np.float32), np.ones((8, 8), np.float32), wb, matrix)


def test_rounding_at_display_white_does_not_toggle_a_finite_edit():
    raw = np.ones((4, 4), dtype=np.float32)
    base = np.broadcast_to(np.float32([1, 4, 3])[:, None, None], (3, 4, 4)).copy()
    base[0, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    corrected = base.copy()
    assert neutral_highlights(corrected, raw) == 1
    np.testing.assert_allclose(corrected, base, atol=3e-6, rtol=0)
