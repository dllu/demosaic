import math

import pytest
import torch

from demosaic.cfa import color_indices, pack
from demosaic.green_spectrum import GreenSpectrum, coherent_green
from demosaic.unified_frame import FrameUnifiedGAT


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GBRG", "GRBG"])
def test_coherent_green_tracks_measured_phase_and_rejects_blank_areas(pattern):
    g = torch.Generator().manual_seed(324)
    h, w = 154, 190
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    target = 0.015 * torch.sin(2 * math.pi * (0.105 * x - 0.078 * y) + 0.41)[None, None]
    sigma = torch.tensor(0.021).reshape(1, 1, 1, 1)
    raw = pack(0.15 + target + sigma * torch.randn(target.shape, generator=g))
    colors = color_indices(pattern)[None]
    empty = torch.zeros_like(raw, dtype=torch.bool)
    result = coherent_green(raw, colors, sigma, empty)
    interior = (..., slice(22, -22), slice(22, -22))
    assert result.shape == target.shape
    assert (result[interior] - target[interior]).square().mean().sqrt() < 0.003
    assert coherent_green(raw, colors, sigma, ~empty).abs().max() == 0
    assert coherent_green(torch.zeros_like(raw), colors, sigma, empty).abs().max() == 0


def test_green_spectrum_has_one_zero_initialized_bottleneck_and_learns_on_partial_windows():
    model = FrameUnifiedGAT("green-spectrum")
    assert "nonlocal" not in model.backbone.m_body._modules
    assert isinstance(model.spectrum, GreenSpectrum)
    raw = torch.rand(2, 4, 19, 21)
    offset = model.spectrum(
        raw, color_indices("GBRG")[None].expand(2, -1), torch.full((2, 1, 1, 1), 0.01), raw >= 1
    )
    assert offset.shape == (2, 512, 5, 6) and offset.count_nonzero() == 0
    offset.sum().backward()
    assert torch.count_nonzero(model.spectrum.projection.weight.grad) > 0
