import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from demosaic.unified_gat import UnifiedGAT, signed_gat
from demosaic.unified_inference import camera_prior, load_unified


@pytest.mark.parametrize(
    "shot,read", [(0, 0), (0, 0.0001), (1e-5, 2e-9), (0.002, 0), (0.002, 2e-5)]
)
def test_signed_gat_matches_centered_transform_and_keeps_below_black(shot, read):
    x = torch.linspace(-0.15, 3, 4097, dtype=torch.float64)
    got = signed_gat(x[None, None, None], shot, read)
    c = read + 3 * shot**2 / 8
    expected = (
        x
        if not shot
        else ((shot * x + c).sign() * (shot * x + c).abs().sqrt() - np.sqrt(c))
        / (np.sqrt(shot + c) - np.sqrt(c))
    )
    torch.testing.assert_close(got.flatten(), expected, rtol=2e-11, atol=2e-12)
    assert torch.all(got.diff() > 0)
    torch.testing.assert_close(
        signed_gat(got, shot, read, inverse=True).flatten(), x, rtol=2e-11, atol=2e-12
    )
    torch.testing.assert_close(
        signed_gat(got.float(), shot, read, inverse=True).double().flatten(),
        x,
        rtol=6e-6,
        atol=6e-7,
    )


def test_single_decoder_handles_missing_and_supplied_geometry_and_all_phases():
    torch.set_num_threads(2)
    model = UnifiedGAT().eval()
    raw = torch.randn(4, 4, 17, 25) * 0.07
    colors = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1], [2, 1, 1, 0], [1, 2, 0, 1]])
    model.set_noise(torch.tensor([0, 0.0001, 0.001, 0.004]), torch.tensor([0, 1e-7, 1e-6, 1e-5]))
    fields = torch.zeros(4, 4, 34, 50)
    fields[:, 0] = torch.linspace(-1, 1, 50)
    fields[:, 3] = torch.linspace(-2, 0, 34)[:, None]
    calls = []
    handle = model.rgb.register_forward_hook(lambda *args: calls.append(True))
    with torch.no_grad():
        blind = model(raw, None, colors)
        prior = model(raw, None, colors, lens_offsets=fields)
    handle.remove()
    assert len(calls) == 2 and prior.shape == (4, 3, 34, 50)
    assert prior.isfinite().all() and not torch.equal(prior, blind)
    z = model(raw, None, colors, lens_offsets=fields, return_gat=True)
    torch.testing.assert_close(signed_gat(z, model.shot, model.read, inverse=True), prior)
    z.mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_load_uses_only_its_own_weights(tmp_path):
    import hashlib

    path = tmp_path / "endpoint.safetensors"
    save_file(
        UnifiedGAT().state_dict(),
        path,
        metadata={"architecture": "UnifiedGAT", "weights": "EMA", "step": "21"},
    )
    model, state, options = load_unified(
        path, hashlib.sha256(path.read_bytes()).hexdigest(), device="cpu"
    )
    assert state["step"] == 21 and isinstance(model, UnifiedGAT)
    assert options["precision"] == "float32"
    with pytest.raises(ValueError, match="hash mismatch"):
        load_unified(path, "0" * 64)
    assert camera_prior("unavailable.npy", (64, 64), camera=False) == (
        None,
        {"prior": "blind", "profile": None},
    )
    with pytest.raises(ValueError, match="requires"):
        camera_prior("unavailable.npy", (64, 64), "embedded", camera=False)


def test_automatic_prior_falls_back_when_metadata_reader_is_unavailable(monkeypatch):
    def unavailable(*_args):
        raise FileNotFoundError("exiftool")

    monkeypatch.setattr("demosaic.optical_calibration.embedded_field", unavailable)
    assert camera_prior("camera.raf", (20, 30))[1]["prior"] == "blind"
    with pytest.raises(ValueError, match="embedded lens prior"):
        camera_prior("camera.raf", (20, 30), "embedded")


def test_noise_contrast_input_basis_preserves_checkpoint_at_handoff():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_unified_gat import fold_duplicate_inputs

    torch.set_num_threads(2)
    plain = UnifiedGAT().eval()
    enhanced = UnifiedGAT(noise_contrasts=True).eval()
    enhanced.load_state_dict(plain.state_dict())
    fold_duplicate_inputs(enhanced.stem.weight)
    raw = torch.rand(2, 4, 19, 26) - 0.01
    layout = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    field = torch.randn(2, 4, 38, 52) * 0.3
    for model in (plain, enhanced):
        model.set_noise(0.001, 1e-6)
    with torch.no_grad():
        a = plain(raw, None, layout, lens_offsets=field, return_gat=True)
        b = enhanced(raw, None, layout, lens_offsets=field, return_gat=True)
    torch.testing.assert_close(a, b, rtol=2e-6, atol=5e-7)
