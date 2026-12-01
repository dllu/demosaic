import pytest
import torch

from demosaic.flat_shading import restore_smooth_regions
from demosaic.formats import PATTERNS


def scene(colors, height, width):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    truth = torch.stack([v + 0.000004 * x + 0.00001 * y for v in (0.02, 0.03, 0.04)])
    raw = torch.empty_like(truth[0])
    for phase, color in enumerate(colors):
        dy, dx = divmod(phase, 2)
        raw[dy::2, dx::2] = truth[color, dy::2, dx::2]
    read = 0.0007**2
    raw += torch.randn(raw.shape, generator=torch.Generator().manual_seed(477)) * read**0.5
    # A tile DC offset and a curved texture absent from the sensor.
    prediction = truth + (x < width // 2) * 0.003 + 0.0005 * torch.sin(x / 9 + torch.sin(y / 13))
    return raw, truth, prediction, read


@pytest.mark.parametrize("pattern", PATTERNS)
def test_smooth_sky_removes_false_structure_and_preserves_points(pattern):
    colors = PATTERNS[pattern]
    raw, truth, pred, read = scene(colors, 384, 392)
    raw[180, 178] += 0.1
    pred[:, 180, 178] += 0.1
    star = pred[:, 180, 178].clone()
    restore_smooth_regions(pred, raw, colors, 0, read, origin=(0, 0), device="cpu")
    clear = (pred - truth)[:, 64:144, 80:312]
    assert clear.square().mean().sqrt() < 0.00012
    torch.testing.assert_close(pred[:, 180, 178], star, rtol=0, atol=1e-7)


def test_coherent_wires_survive_a_high_nominal_noise_estimate():
    colors = PATTERNS["BGGR"]
    raw, truth, _, read = scene(colors, 288, 312)
    y, x = torch.meshgrid(torch.arange(288), torch.arange(312), indexing="ij")
    wires = 0.0025 * torch.cos(0.64 * x + 0.2 * y)
    raw += wires
    pred = truth + wires
    before = pred.clone()
    restore_smooth_regions(pred, raw, colors, 0.001, read, origin=(0, 0), device="cpu")
    torch.testing.assert_close(
        pred[:, 24:-24, 24:-24], before[:, 24:-24, 24:-24], atol=1e-7, rtol=0
    )


def test_roi_matches_full_frame_including_short_edge_cells():
    raw, _, rgb, read = scene(PATTERNS["GRBG"], 1043, 2037)
    full = rgb.clone()
    kwargs = {"colors": PATTERNS["GRBG"], "shot": 0, "read": read, "device": "cpu"}
    restore_smooth_regions(full, raw, **kwargs, origin=(0, 0))
    for x, y, w, h in [(992, 304, 133, 119), (1984, 992, 53, 51)]:
        # Match restore_tiled's expansion of a requested ROI for interpolation.
        l, t = x // 8 * 8 - 32, y // 8 * 8 - 32
        part = rgb[:, t : (y + h + 7) // 8 * 8 + 32, l : (x + w + 7) // 8 * 8 + 32].clone()
        restore_smooth_regions(part, raw, **kwargs, origin=(l, t))
        torch.testing.assert_close(
            part[:, y - t : y - t + h, x - l : x - l + w],
            full[:, y : y + h, x : x + w],
            rtol=0,
            atol=2e-7,
        )


def test_zero_noise_and_tiny_sensors_are_unchanged():
    for h, read in [(127, 0), (31, 0.001)]:
        raw, _, rgb, _ = scene(PATTERNS["RGGB"], h, 152)
        before = rgb.clone()
        assert (
            restore_smooth_regions(rgb, raw, PATTERNS["RGGB"], 0, read, origin=(0, 0), device="cpu")
            == 0
        )
        assert torch.equal(before, rgb)


def test_single_extreme_site_does_not_keep_a_square_of_sky_texture():
    colors = PATTERNS["RGGB"]
    raw, truth, rgb, read = scene(colors, 384, 392)
    y, x = 176, 144
    raw[y, x] = truth[0, y, x] + 8 * read**0.5
    rgb[:, y, x] += 0.008
    peak = rgb[:, y, x].clone()
    restore_smooth_regions(rgb, raw, colors, 0, read, origin=(0, 0), device="cpu")
    torch.testing.assert_close(rgb[:, y, x], peak, rtol=0, atol=1e-7)
    surrounding = (rgb - truth)[:, y + 8 : y + 15, x - 5 : x + 6]
    assert surrounding.abs().max() < 0.00012
