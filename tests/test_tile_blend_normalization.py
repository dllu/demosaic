import pytest
import torch

from demosaic.inference import _normalize_tile_blend, positions


@pytest.mark.parametrize(
    ("height", "width", "tile", "step"),
    [(32, 32, 32, 32), (64, 96, 32, 32), (114, 272, 32, 24), (50, 32, 32, 4), (44, 76, 32, 2)],
)
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float64])
def test_strip_normalization_matches_row_major_fp32(height, width, tile, step, weight_dtype):
    ys, xs = positions(height, tile, step), positions(width, tile, step)
    edge = torch.hann_window(tile, periodic=False, dtype=weight_dtype).clamp_min(0.02)
    weight = edge[:, None] * edge[None, :]
    normalizer = torch.zeros(height, width)
    for y in ys:
        for x in xs:
            normalizer[y : y + tile, x : x + tile].add_(weight)
    values = torch.randn(3, height, width, generator=torch.Generator().manual_seed(186))
    expected = values / normalizer.clamp_min(1e-12)
    _normalize_tile_blend(values, weight, ys, xs)
    assert torch.equal(values, expected)
