import pytest
import torch
from torch.nn import functional as F

from demosaic.optical_output import OpticalOutputKernel, output_factor


@pytest.mark.parametrize("mode", ["uniform", "measured"])
def test_single_projection_matches_per_pixel_kernel(mode):
    gen = torch.Generator().manual_seed(71)
    x = torch.randn(3, 5, 13, 17, generator=gen, dtype=torch.float64)
    w = torch.randn(3, 5, 3, 3, generator=gen, dtype=x.dtype)
    module = OpticalOutputKernel(5, mode).double()
    with torch.no_grad():
        module.coefficients.normal_(generator=gen)
    delta = module.kernel_delta()
    torch.testing.assert_close(delta.sum((-1, -2)), torch.zeros_like(delta[:, :, 0, 0]))
    sigma = torch.rand(3, 3, 1, 1, generator=gen, dtype=x.dtype)
    gain = output_factor(sigma, torch.tensor([True, False, True])[:, None, None, None])
    if mode == "measured":
        gain = gain * torch.rand(3, 1, 13, 17, generator=gen, dtype=x.dtype)
    y = module(x, w, gain)
    expected = F.conv2d(x, w, padding=1) + gain * F.conv2d(x, delta, padding=1)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(y[1], F.conv2d(x[1:2], w, padding=1)[0])
    y[:, :, 2:-2, 2:-2].square().mean().backward()
    assert torch.isfinite(module.coefficients.grad).all() and module.coefficients.grad.norm() > 0


def test_measured_psf_respects_original_detector_cutoffs_and_local_noise():
    raw = torch.full((2, 4, 19, 23), 0.25)
    raw[:, :, ::2, ::2] += 0.25
    raw[0, 3, 6, 7] = 0.8
    cutoff = torch.tensor([1.0, 0.99, 1.0, 0.8])[:, None, None]
    width = torch.ones(1, 3, 1, 1)
    support = torch.ones_like(raw[:, :1])
    support[1].zero_()
    factor = output_factor(
        width, torch.ones_like(width[:, :1]), support=support,
        raw=raw, cutoff=cutoff, shot=0.001, read=1e-6,
    )
    assert factor.shape == (2, 3, 38, 46)
    assert torch.count_nonzero(factor[0, :, 12:14, 14:16]) == 0
    assert torch.count_nonzero(factor[1]) == 0
    assert torch.all((factor[0, :, -1, -1] > 0.45) & (factor[0, :, -1, -1] <= 0.5))
