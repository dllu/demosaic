import torch

from demosaic.optical_decoder import OpticalDecoder
from demosaic.pretrained_rgb import RgbRestorationTrunk


def test_psf_conditioning_preserves_the_ordinary_blocks_and_learns_inside_them():
    torch.manual_seed(181)
    trunk = RgbRestorationTrunk().requires_grad_(False).eval()
    optics = OpticalDecoder()
    quarter = torch.randn(1, 256, 4, 6)
    quarter_skip = torch.randn_like(quarter)
    half_skip = torch.randn(1, 128, 8, 12)
    supported = torch.rand(1, 3, 16, 24)
    ordinary = trunk.m_up1(trunk.m_up2(quarter + quarter_skip) + half_skip)
    calibrated = optics(trunk, quarter, quarter_skip, half_skip, supported)
    torch.testing.assert_close(calibrated, ordinary, rtol=0, atol=0)
    (calibrated * torch.randn_like(calibrated)).mean().backward()
    for projection in (optics.full_scale, optics.half_scale):
        assert projection.weight.grad.abs().flatten(1).sum(1).min() > 0
        with torch.no_grad():
            projection.weight.normal_(std=0.3)
    with torch.no_grad():
        zero = optics(trunk, quarter, quarter_skip, half_skip, torch.zeros_like(supported))
        torch.testing.assert_close(zero, ordinary, rtol=0, atol=0)
        changed = optics(trunk, quarter, quarter_skip, half_skip, supported)
        assert (changed - ordinary).abs().mean() > 0.001


def test_narrow_psf_block_preserves_spatial_gains_on_duplicate_features():
    from demosaic.pretrained_rgb import ResidualBlock

    torch.manual_seed(62)
    channels, hidden = 8, 4
    dense = torch.nn.Sequential(torch.nn.Identity(), *(ResidualBlock(channels) for _ in range(4)))
    narrow = torch.nn.Sequential(
        torch.nn.Identity(), *(ResidualBlock(channels, hidden) for _ in range(4))
    )
    features = torch.randn(1, channels, 13, 17)
    gains = torch.randn(1, 4 * hidden, 13, 17).tanh()
    with torch.no_grad():
        for original, reduced in zip(list(dense)[1:], list(narrow)[1:], strict=True):
            first, last = original.res[0].weight, original.res[2].weight
            first[hidden:].copy_(first[:hidden])
            reduced.res[0].weight.copy_(first[:hidden])
            reduced.res[2].weight.copy_(last[:, :hidden] + last[:, hidden:])
        dense_gains = torch.cat([torch.cat((g, g), dim=1) for g in gains.chunk(4, dim=1)], dim=1)
        torch.testing.assert_close(
            OpticalDecoder.stage(narrow, features, gains),
            OpticalDecoder.stage(dense, features, dense_gains),
            atol=2e-6, rtol=1e-5,
        )
