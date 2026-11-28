import numpy as np
import pytest
import torch

from demosaic.adc_detail import apply_adc_detail
from demosaic.cfa import PATTERNS, unpack
from demosaic.inference import restore_tiled


class TilePrediction(torch.nn.Module):
    def forward(self, packed, variance, colors, wb, matrix):
        raw = unpack(packed)
        # Includes a tile-dependent term to exercise correction after blending.
        base = 0.6 * raw + raw.mean((-2, -1), keepdim=True) * 0.1
        return torch.cat((base - 0.12, base, base + 0.16), dim=1)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_postblend_correction_and_censoring(pattern):
    raw = np.random.default_rng(423).uniform(0.001, 0.999, (139, 95)).astype(np.float32)
    raw[::7, :4] = [0, 1 / 65535, 1 - 1 / 65535, 1.1]
    colors = np.asarray(PATTERNS[pattern])
    wb = np.array([1.9, 1, 1.3], dtype=np.float32)
    options = {
        "shot": 0,
        "read": 0,
        "tile": 64,
        "overlap": 16,
        "batch_size": 2,
        "device": "cpu",
        "wb": wb,
    }
    initial, _ = restore_tiled(TilePrediction(), raw, colors[None], **options)
    result, stats = restore_tiled(TilePrediction(), raw, colors[None], adc_detail=True, **options)
    assert result.shape == initial.shape and result.dtype == torch.float32
    assert stats["adc_detail"]["applied"]
    grid = np.tile(colors.reshape(2, 2), (70, 48))[:139, :95]
    yy, xx = np.indices(raw.shape)
    measured = initial.numpy()[grid, yy, xx]
    scaled = np.maximum(initial.numpy() * wb[:, None, None], 0) + 0.025
    slope = (scaled / scaled[grid, yy, xx]).clip(0.125, 8) * (wb[grid] / wb[:, None, None])
    expected = initial.numpy() + (raw - measured) * slope
    valid = (raw > 1 / 65535) & (raw < 1 - 1 / 65535)
    expected[grid, yy, xx] = raw
    expected[:, ~valid] = initial.numpy()[:, ~valid]
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("noise", [(1e-9, 0), (0, 1e-12)])
def test_positive_noise_bypasses_detail(noise):
    raw = torch.full((32, 32), 0.2)
    args = {"shot": noise[0], "read": noise[1], "tile": 32, "overlap": 0, "device": "cpu"}
    a, _ = restore_tiled(TilePrediction(), raw, PATTERNS["GRBG"], **args)
    b, stats = restore_tiled(TilePrediction(), raw, PATTERNS["GRBG"], adc_detail=True, **args)
    assert torch.equal(a, b)
    assert stats["adc_detail"] == {"applied": False, "seconds": 0.0}


@pytest.mark.parametrize("pattern", PATTERNS)
def test_constant_cell_requires_all_nine_complete_and_uncensored(pattern):
    c = np.array(PATTERNS[pattern])
    palette = np.array([0.125, 0.25, 0.5], np.float32)
    raw = np.tile(palette[c].reshape(2, 2), (72, 24))
    rgb = np.full((3, *raw.shape), 0.02, np.float32)
    raw[126, 20] = 0
    apply_adc_detail(rgb, raw, c, None)
    for channel in range(3):
        assert (rgb[channel, 118:134, 26:32] == palette[channel]).all()
    np.testing.assert_array_equal(rgb[:, 126, 20], np.full(3, 0.02, np.float32))
    # The censored neighbor disqualifies an adjacent cell across the strip boundary.
    assert not np.array_equal(rgb[:, 128, 22], palette)


def test_tiff_option_requires_explicit_adc_only_conditioning(tmp_path):
    import json

    import tifffile

    from demosaic.cli import main
    from demosaic.model import JointDemosaic, ModelConfig

    config = ModelConfig(
        width=4, encoder_blocks=(1,), middle_blocks=0, decoder_blocks=(1,), attention=False
    )
    model = JointDemosaic(config)
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"model_config": config.to_dict(), "model": model.state_dict()}, checkpoint)
    raw = np.random.default_rng(27).integers(200, 40000, (36, 39), dtype=np.uint16)
    source = tmp_path / "input.npy"
    np.save(source, raw)
    profile = tmp_path / "zero.json"
    profile.write_text(json.dumps({"reliable": True, "shot": 0, "read": 0}))
    for name, coeffs in (
        ("estimated", ["--noise-profile", str(profile)]),
        ("adc", ["--shot", "0", "--read", "0"]),
    ):
        output = tmp_path / f"{name}.tif"
        main(
            [
                "infer",
                str(checkpoint),
                str(source),
                str(output),
                "--device",
                "cpu",
                "--tile",
                "32",
                "--overlap",
                "16",
                "--adc-detail",
                *coeffs,
            ]
        )
        receipt = json.loads(output.with_suffix(".json").read_text())["adc_detail"]
        assert receipt["requested"] and receipt["applied"] == (name == "adc")
    restored = tifffile.imread(tmp_path / "adc.tif")
    for phase, measured in enumerate(PATTERNS["RGGB"]):
        y, x = divmod(phase, 2)
        np.testing.assert_array_equal(restored[y::2, x::2, measured], raw[y::2, x::2])
