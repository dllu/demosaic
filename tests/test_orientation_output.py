import pytest
import torch
from torch import nn

from demosaic.orientation_output import install_orientation_output
from demosaic.spectral_coordinates import LinearSpectrumCoordinates
from demosaic.unified_camera_stem import CameraStemGAT


def test_initial_orientation_outputs_preserve_rgb_and_the_measured_band():
    torch.manual_seed(510)
    model = CameraStemGAT()
    model.spectral_coordinates = LinearSpectrumCoordinates(green_reference=True)
    original = model.backbone.m_tail
    x = torch.randn(1, 64, 24, 28)
    raw = torch.randn(1, 4, 32, 40) * 0.012 + 0.02
    colors = torch.tensor([[2, 1, 1, 0]])
    offsets = torch.zeros(1, 4, 64, 80)
    shot, read = (torch.full((1, 1, 1, 1), v) for v in (0.001, 2e-6))
    args = (raw, colors, offsets, torch.ones_like(raw), shot, read, model.noise_scale(shot, read))
    with torch.no_grad():
        summed = model.spectral_coordinates(*args)
        install_orientation_output(model)
        rgb, logits = model.backbone.m_tail(x).chunk(2, dim=1)
        torch.testing.assert_close(rgb, original(x))
        assert torch.equal(2 * logits.sigmoid(), torch.ones_like(logits))
        grouped = model.spectral_coordinates(*args)
        for idx in (0, 1, 2, 4):
            torch.testing.assert_close(summed[idx], grouped[idx])
        assert grouped[3].shape == (1, 3, 3, 64, 80)
        torch.testing.assert_close(summed[3], grouped[3].sum(1))
        adc = list(args)
        adc[4:7] = [torch.zeros_like(shot)] * 3
        assert torch.count_nonzero(model.spectral_coordinates(*adc)[3]) == 0


def test_spatial_gains_require_registered_components():
    with pytest.raises(ValueError, match="registered"):
        install_orientation_output(nn.Module())


def test_standalone_warm_start_preserves_calibration_across_scalar_root_solvers(tmp_path):
    import hashlib
    import json
    import sys
    from pathlib import Path

    from safetensors.torch import save_file

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from decoder_warm_start import initialize_decoder

    model = nn.Module()
    model.stem = nn.Conv2d(3, 4, 1)
    archive = tmp_path / "parent.safetensors"
    trained = {"prior": 0.0007527395682213747, "scale": 2.998109747597715}
    meta = {"architecture": "CameraStemGAT", "read_likelihood": json.dumps(trained)}
    save_file(model.state_dict(), archive, metadata=meta)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    local = dict(trained, scale=2.9981097475977143)
    expected = {"architecture": "CameraStemGAT"}
    extra = initialize_decoder(model, archive, digest, {"read_likelihood": json.dumps(local)}, expected)
    assert extra["read_likelihood"] == meta["read_likelihood"]
    assert model.read_likelihood.scale == trained["scale"]
    with pytest.raises(ValueError, match="read_likelihood"):
        initialize_decoder(model, archive, digest,
                           {"read_likelihood": json.dumps(dict(local, scale=2.9))}, expected)
