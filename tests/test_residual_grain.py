import importlib.util

import pytest
import torch

from demosaic.residual_grain import (
    VARIANCE_FRACTION,
    _torch_filter,
    camera_weights,
    prepare_grain_filter,
)


def test_neutral_checkerboard_has_analytic_half_luminance_correction():
    x, y = torch.meshgrid(torch.arange(32), torch.arange(40), indexing="ij")
    detail = torch.where((x + y) % 2 == 0, 0.003, -0.003)
    value = 0.04
    gains = torch.tensor([[1.7, 1.0, 2.3]])
    rgb = ((value + detail) / gains[..., None, None]).expand(2, -1, -1, -1)
    matrix = torch.tensor([[1.5, -0.4, -0.1], [-0.2, 1.3, -0.1], [-0.11, 0.1, 1.01]])
    shot, read = 0.00128, 6.5536e-6
    apply = prepare_grain_filter(gains, matrix, torch.device("cpu"), shot, read)
    noise = VARIANCE_FRACTION * (shot * value * gains + read * gains.square()).mean()
    shrink = 0.5 * noise / (noise + detail.square() + 1e-12)
    expected = rgb - shrink * detail / gains[..., None, None]
    torch.testing.assert_close(apply(rgb), expected, atol=8e-8, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not importlib.util.find_spec("triton"),
    reason="Requires CUDA Triton",
)
@pytest.mark.parametrize("height,width", [(3, 2), (31, 49), (96, 128)])
@pytest.mark.parametrize("channels_last", [True, False])
def test_cuda_matches_reference_at_odd_edges_and_across_batch(height, width, channels_last):
    device = torch.device("cuda")
    rgb = torch.rand((2, 3, height, width), generator=torch.Generator().manual_seed(18)) * 0.08
    rgb[0] = 0.039 + rgb[0] * 1e-4
    rgb[:, 1, 0, 0] = -0.002
    wb = torch.tensor([1.7, 1.0, 2.3])
    matrix = torch.tensor([[1.46, -0.38, -0.08], [-0.1, 1.29, -0.19], [0.1, -0.3, 1.2]])
    gains, luma = camera_weights(wb, matrix, rgb.device)
    noise = 0.00128, 6.5536e-6
    want = _torch_filter(rgb, gains, luma, *noise)
    inputs = rgb.cuda()
    if channels_last:
        inputs = inputs.contiguous(memory_format=torch.channels_last)
    got = prepare_grain_filter(wb.cuda(), matrix.cuda(), device, *noise)(inputs)
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=2e-7)
