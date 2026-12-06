import pytest
import torch
from torch import nn

from demosaic.backbones.restormer import RelativePosition
from demosaic.cfa import mosaic
from demosaic.unified_backbone import NativeSensorBackbone


def test_separable_attention_matches_dense_relative_logits_and_gradients():
    gen = torch.Generator().manual_seed(41)
    position = RelativePosition().double()
    q, k, v = [
        torch.randn(2, 2, count, 16, dtype=torch.double, generator=gen, requires_grad=True)
        for count in (64, 144, 144)
    ]
    qry = torch.arange(64)
    key = torch.arange(144)
    ry = 11 + (key // 12)[None, :] - (qry // 8)[:, None]
    rx = 11 + (key % 12)[None, :] - (qry % 8)[:, None]
    bias = torch.einsum("bhid,ijd->bhij", q, position.rel_height[ry] + position.rel_width[rx])
    dense = torch.softmax(q @ k.transpose(-1, -2) + bias, -1) @ v
    efficient = position(q, k, v)
    torch.testing.assert_close(efficient, dense)
    dy = torch.randn(dense.shape, generator=gen, dtype=dense.dtype)
    params = (q, k, v, position.rel_height, position.rel_width)
    for observed, expected in zip(
        torch.autograd.grad(efficient, params, dy),
        torch.autograd.grad(dense, params, dy),
        strict=True,
    ):
        torch.testing.assert_close(observed, expected)


def test_composed_dark_region_is_independent_of_distant_lamp():
    # An intentionally global operation within each domain tests the outer
    # support guarantee even when every inner attention weight is nonzero.
    class Probe(nn.Module):
        sensor_residual = NativeSensorBackbone.sensor_residual

        def patch_residual(self, x):
            return x.mean((-2, -1), keepdim=True).expand_as(x)

    probe = Probe()
    dark = torch.zeros(1, 3, 1024, 1024)
    lamp = dark.clone()
    lamp[..., 60:68, 60:68] = 1
    changed = probe.sensor_residual(lamp) - probe.sensor_residual(dark)
    assert changed[..., 64, 64].min() > 0
    assert changed[..., 512:768, 512:768].count_nonzero() == 0


@pytest.mark.parametrize("family", ["restormer", "xrestormer", "nafx"])
def test_registered_adc_sites_and_odd_attention_padding(family):
    model = NativeSensorBackbone(family)
    model.set_radiometry([[0, -0.02, 0.68], [0.1, -0.1, 1.0]])
    model.set_electron_anchors([[1e-5, 2e-9], [1e-3, 2e-6]])
    model.set_noise(0.0, 0.0)
    raw = torch.rand(1, 4, 19, 23) * 0.8 + 0.03
    colors = torch.tensor([[1, 2, 0, 1]])
    with torch.no_grad():
        out = model(raw, None, colors)
    assert out.shape == (1, 3, 38, 46)
    torch.testing.assert_close(mosaic(out, colors), raw, atol=1e-5, rtol=1e-5)
