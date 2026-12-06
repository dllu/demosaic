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
