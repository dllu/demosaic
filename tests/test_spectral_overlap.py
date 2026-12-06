import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerated Bayer overlap requires CUDA")
@pytest.mark.parametrize("height,width", [(20, 24), (19, 25), (2, 3)])
def test_fourier_overlap_matches_window_fold_for_all_bayer_phases(height, width):
    pytest.importorskip("triton")
    from demosaic.spectral_overlap import reconstruct

    side = 8 if height > 4 else 4
    step = side // 2
    ny = (height + step - 1) // step + 1
    nx = (width + step - 1) // step + 1
    g = torch.Generator(device="cuda").manual_seed(7261)
    tiles = torch.randn(2, ny, nx, 4, side, side, device="cuda", generator=g)
    window = torch.rand(side, side, device="cuda", generator=g)
    columns = (tiles * window).permute(0, 3, 4, 5, 1, 2).reshape(2, 4 * side**2, -1)
    padded = ((ny - 1) * step + side, (nx - 1) * step + side)
    num = F.fold(columns, padded, side, stride=step)
    den = F.fold(window.square().reshape(1, -1, 1).expand(1, -1, ny * nx),
                 padded, side, stride=step)
    ref = F.pixel_shuffle((num / den.clamp_min(1e-7))[..., step:step+height, step:step+width], 2)
    torch.testing.assert_close(reconstruct(tiles, window, height, width), ref, atol=1e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerated Bayer overlap requires CUDA")
@pytest.mark.parametrize("size,empty", [((34, 39), False), ((4, 3), True)])
def test_sparse_sector_synthesis_retains_missing_window_weights(size, empty):
    pytest.importorskip("triton")
    from demosaic.spectral_overlap import reconstruct, reconstruct_sectors

    h, w = size
    n = 8
    step = n // 2
    ny, nx = ((length + step - 1) // step + 1 for length in size)
    rng = torch.Generator(device="cuda").manual_seed(14702)
    tiles = torch.randn(2, ny, nx, n, n, generator=rng, device="cuda")
    freq = torch.fft.rfft2(tiles)
    check = torch.fft.rfft2(tiles.flip((-2,)))
    fy = torch.fft.fftfreq(n, device="cuda")[:, None]
    fx = torch.fft.rfftfreq(n, device="cuda")[None, :]
    sectors = (torch.atan2(fy, fx).remainder(torch.pi) * (3 / torch.pi) + 0.5).long() % 3
    support = torch.rand(freq.shape, device="cuda", generator=rng) > 0.72
    support[0, ::2] = False
    support[1, :, ::2] = False
    if empty:
        support.zero_()
    freq = freq * support
    check = check * support
    axis = torch.hann_window(n, device="cuda", periodic=True)
    window = axis[:, None] * axis
    phases = torch.stack([torch.exp(1j * torch.pi * (fy * (p // 2) + fx * (p % 2))) for p in range(4)])
    gain = 1 + fx.square() + fy.square()
    inverse = gain.sqrt()
    result = reconstruct_sectors(freq, check, support, sectors, gain, inverse, phases, window, h, w)
    for arm in range(3):
        measured = freq * (sectors == arm)
        for field, spectrum in enumerate((measured, measured * gain * inverse, check * (sectors == arm))):
            dense = torch.fft.irfft2(spectrum[:, :, :, None] * phases, s=(n, n))
            expected = reconstruct(dense, window, h, w)
            torch.testing.assert_close(result[:, arm, field], expected, rtol=0, atol=0)
