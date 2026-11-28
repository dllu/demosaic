import pytest
import torch
from torch.nn import functional as F

from demosaic.cfa import color_indices, unpack
from demosaic.inference import restore_tiled
from demosaic.partial_clipping import _offset_grid, correct_partial_clipping


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GBRG", "GRBG"])
def test_partial_clipping_recovers_only_the_measured_colour(pattern):
    colors = color_indices(pattern)
    gen = torch.Generator().manual_seed(42)
    phases = torch.randn((4, 28, 269), generator=gen) * 0.01
    phases += torch.tensor([0.46, 1.0, 0.79])[colors, None, None]
    raw = unpack(phases.clamp_max(1)[None])[0, 0]
    model = torch.tensor([0.46, 1.10, 0.79])[:, None, None].expand(3, *raw.shape).clone()
    pred = model.clone()
    count = correct_partial_clipping(pred, raw, colors, 0.0001, 0, "cpu")
    assert count > 0
    assert (pred[1, 8:-8, 8:-8] - 1).abs().mean() < 0.006
    assert torch.equal(model[[0, 2]], pred[[0, 2]])
    # Compare across the 512-pixel processing boundary and partial last cell.
    grid = _offset_grid(model, raw, colors.tolist(), 0.01)
    dense = F.interpolate(grid, scale_factor=8, mode="bilinear", align_corners=False)[0]
    torch.testing.assert_close(pred, model + dense[:, : raw.shape[0], : raw.shape[1]])


@pytest.mark.parametrize("case", ["fully_clipped", "unclipped", "high_contrast", "adc_only"])
def test_no_edit_without_partial_clipping_evidence(case):
    raw = torch.ones(48, 64)
    shot = 0.00002
    if case == "unclipped":
        raw.fill_(0.9)
    elif case == "high_contrast":
        raw[:, 2::4] = 0.65
        raw[:, 3::4] = 0.65
    elif case == "adc_only":
        raw[:, 2::4] = 0.998
        shot = 0
    rgb = torch.full((3, *raw.shape), 1.12)
    prior = rgb.clone()
    assert correct_partial_clipping(rgb, raw, [0, 1, 1, 2], shot, 0, "cpu") == 0
    assert torch.equal(rgb, prior)


def test_partial_clipping_on_an_odd_tiled_frame():
    class ConstantModel(torch.nn.Module):
        def forward(self, packed, variance, colors, wb, matrix):
            return torch.full_like(unpack(packed).expand(-1, 3, -1, -1), 1.1)

    raw = (1 + 0.01 * torch.randn(53, 67, generator=torch.Generator().manual_seed(18))).clamp_max(1)
    rgb, stats = restore_tiled(
        ConstantModel(),
        raw,
        color_indices("BGGR")[None],
        shot=0.0001,
        read=0,
        tile=32,
        overlap=8,
        device="cpu",
        partial_clipping=True,
    )
    assert rgb.shape == (3, 53, 67)
    assert abs(float(rgb.mean()) - 1) < 0.01
    assert stats["partial_clipping"]["active_grid_locations"] > 0


def test_sparse_support_crosses_colour_and_filter_block_boundaries():
    raw = torch.full((58, 540), 0.8)
    patch = torch.randn(20, 8, generator=torch.Generator().manual_seed(72))
    raw[16:56:2, 508:524:2] = (1 + 0.01 * patch).clamp_max(1)
    base = torch.full((3, *raw.shape), 1.12)
    colors = [0, 1, 1, 2]
    dense = F.interpolate(
        _offset_grid(base, raw, colors, 0.01),
        scale_factor=8,
        mode="bilinear",
        align_corners=False,
    )[0, :, :58, :540]
    rgb = base.clone()
    assert correct_partial_clipping(rgb, raw, colors, 0.0001, 0, "cpu") > 0
    assert torch.count_nonzero(dense[0, :, :512]) and torch.count_nonzero(dense[0, :, 512:])
    torch.testing.assert_close(rgb, base + dense)
