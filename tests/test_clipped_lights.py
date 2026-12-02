import numpy as np
import pytest
import torch

from demosaic.cfa import unpack
from demosaic.highlights import restore_clipped_lights
from demosaic.inference import restore_tiled


@pytest.mark.parametrize("dy, dx", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_clipped_point_keeps_headroom_and_recovers_a_bright_core(dy, dx):
    # The sliding Bayer footprint can start on any phase, including across strips.
    y, x = 135 + dy, 20 + dx
    raw = np.zeros((159, 51), np.float32)
    core = np.s_[:, y : y + 3, x : x + 3]
    raw[core[1:]] = 1.03
    wb = np.array([1.7, 1, 2], np.float32)
    matrix = np.array([[1.1, 0.1, -0.2], [-0.1, 1.4, -0.3], [0, -0.3, 1.3]], np.float32)
    transform = matrix * wb
    rgb = np.broadcast_to(np.float32([0.3, 0.7, 2.0])[:, None, None], (3, *raw.shape)).copy()
    rgb[:, y, x] = 0
    before = rgb.copy()
    assert restore_clipped_lights(rgb, raw, wb, matrix) == 9
    display = transform @ rgb[core].reshape(3, 9)
    assert rgb[core].min() >= 1 - 1e-6
    assert display.min() >= 1 - 1e-6
    np.testing.assert_allclose(display[:, -1].max(), (transform @ before[:, y + 2, x + 2]).max())
    outside = raw == 0
    np.testing.assert_array_equal(rgb[:, outside], before[:, outside])


def test_preserves_colored_clipping_hot_sites_broad_surfaces_and_valid_predictions():
    raw = np.zeros((99, 101), np.float32)
    raw[20:24, 20:24] = 1
    raw[20:24:2, 20:24:2] = 0.3  # One usable Bayer phase in every cell.
    raw[60, 20] = 1
    raw[40:, 40:] = 1
    raw[18:20, 60:62] = 1
    rgb = np.broadcast_to(np.float32([0.5, 0.7, 1.5])[:, None, None], (3, *raw.shape)).copy()
    rgb[:, 18:20, 60:62] = np.float32([1.4, 1.5, 2.3])[:, None, None]
    old = rgb.copy()
    assert restore_clipped_lights(rgb, raw) == 0
    np.testing.assert_array_equal(rgb, old)


class DimCore(torch.nn.Module):
    def forward(self, packed, variance, colors, wb, matrix):
        return (0.1 * unpack(packed)).expand(-1, 3, -1, -1)


def test_odd_sensor_roi_uses_full_frame_surround_and_soft_clipping_weight():
    raw = np.zeros((131, 127), np.float32)
    raw[65:68, 63:66] = 0.98
    options = {
        "shot": 0,
        "read": 0,
        "tile": 32,
        "overlap": 8,
        "device": "cpu",
        "clipped_lights": True,
    }
    model, colors = DimCore(), [1, 2, 0, 1]
    full, _ = restore_tiled(model, raw, colors, **options)
    pixel, _ = restore_tiled(model, raw, colors, roi=(65, 65, 1, 1), **options)
    np.testing.assert_allclose(pixel, full[:, 65:66, 65:66], atol=1e-6)
    np.testing.assert_allclose(pixel, 0.098 + 0.5 * (1 - 0.098), atol=2e-6)
