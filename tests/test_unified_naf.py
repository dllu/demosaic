import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from demosaic.cfa import color_indices, mosaic
from demosaic.native_spectrum import measurement_features
from demosaic.unified_gat import signed_gat
from demosaic.unified_naf import SensorNAF


def test_adc_transform_has_identity_gradient_in_mixed_batch():
    x = torch.tensor([0.0, -0.02, 0.25]).view(3, 1, 1, 1).requires_grad_()
    a, b = torch.tensor([0.0, 0.0, 0.001]), torch.tensor([0.0, 0.0, 2e-6])
    y = signed_gat(x, a, b)
    y.sum().backward()
    torch.testing.assert_close(y[:2], x[:2])
    torch.testing.assert_close(x.grad[:2], torch.ones_like(x[:2]))
    assert torch.isfinite(x.grad).all()


def test_native_spectrum_constant_and_clipped_are_null():
    torch.set_num_threads(2)
    z = torch.tensor([0.3, 0.4, 0.7, 0.2])[None, :, None, None].expand(4, -1, 25, 34)
    colors = torch.stack([color_indices(p) for p in ("RGGB", "BGGR", "GBRG", "GRBG")])
    noise = torch.full((4, 1, 1, 1), 0.001)
    for clipped in (torch.ones_like(z, dtype=torch.bool), torch.zeros_like(z, dtype=torch.bool)):
        f = measurement_features(z, colors, clipped, noise)
        assert f.shape == (4, 9, 50, 68)
        assert float(f.abs().max()) < 1e-5


def test_native_adc_consistency_preserves_measured_sites_and_clip_inequality():
    torch.set_num_threads(2)
    model = SensorNAF().eval()
    raw = torch.rand(1, 4, 23, 29) * 0.7
    raw[:, :, 8:16, 8:16] = 1
    colors = color_indices("GBRG")[None]
    with torch.inference_mode():
        y = model(
            raw, None, colors, frame_coefficients=torch.zeros(1, 2, 4), blur_sigma=torch.zeros(1, 3)
        )
    measured = mosaic(y, colors)
    torch.testing.assert_close(measured[raw < 1], raw[raw < 1], rtol=0, atol=1e-6)
    assert torch.all(measured[raw == 1] >= 1 - 0.51 / 65535)
    assert torch.isfinite(y).all()


def test_spectral_phase_on_independent_colored_sublattices():
    from demosaic.native_spectrum import spectral_bands

    side = 128
    x = torch.arange(side)
    wave = torch.cos(2 * torch.pi * (7 * x[None] + 9 * x[:, None]) / side)
    amplitude = torch.tensor([0.14, 0.08, -0.11])[None, :, None, None]
    truth = 0.4 + amplitude * wave
    colors = torch.stack([color_indices(p) for p in ("RGGB", "GBRG", "GRBG", "BGGR")])
    raw = mosaic(truth.expand(4, -1, -1, -1), colors)
    band = spectral_bands(
        raw, colors, torch.zeros_like(raw, dtype=torch.bool), torch.full((4, 1, 1, 1), 0.001), 64
    )
    actual = band[..., 32:-32, 32:-32].flatten(2)
    expected = (amplitude * wave)[..., 32:-32, 32:-32].flatten(2)
    assert (torch.nn.functional.cosine_similarity(actual, expected, dim=2) > 0.995).all()


def test_noise_anchor_preserves_adc_and_suppresses_spatially_white_noise():
    from demosaic.noise_anchor import NoiseAnchor

    model = NoiseAnchor()
    generator = torch.Generator().manual_seed(9115)
    rgb = torch.randn(2, 3, 64, 64, generator=generator) * 0.02 + 0.25
    noise = torch.tensor([0.0, 0.025]).reshape(2, 1, 1, 1)
    result = model(rgb, noise)
    torch.testing.assert_close(result[0], rgb[0], atol=0, rtol=0)
    assert result[1, :, 16:-16, 16:-16].std() < 0.65 * rgb[1, :, 16:-16, 16:-16].std()
    constant = torch.full_like(rgb, 0.25)
    torch.testing.assert_close(model(constant, noise), constant, atol=1e-7, rtol=0)


def test_expanding_pretrained_frame_stem_preserves_restoration_and_trains_new_inputs():
    from demosaic.unified_frame import FrameUnifiedGAT
    from demosaic.unified_native_frame import NativeFrameGAT

    torch.set_num_threads(2)
    torch.manual_seed(2774)
    parent = FrameUnifiedGAT().eval()
    torch.nn.init.normal_(parent.condition.weight, std=0.01)
    model = NativeFrameGAT().eval()
    model.initialize_attention(parent.state_dict())
    raw = torch.rand(1, 4, 32, 32) * 0.3
    colors = color_indices("BGGR")[None]
    for m in (parent, model):
        m.set_noise(0.00015, 6e-8)
    args = (raw, None, colors)
    kw = {"blur_sigma": torch.zeros(1, 3), "lens_offsets": torch.zeros(1, 4, 64, 64)}
    with torch.no_grad():
        torch.testing.assert_close(model(*args, **kw), parent(*args, **kw), atol=2e-6, rtol=1e-5)
    model.train()
    out, aux = model(*args, **kw, return_aux=True)
    assert aux["latent"].shape == (1, 512, 8, 8)
    out.square().mean().backward()
    assert model.stem.weight.grad[:, 21:].abs().max() > 0


def test_nested_photons_preserve_marginals_and_unchanged_detector_values():
    from coupled_sensor_training import coupled_observation

    torch.manual_seed(28086)
    # Each site has a different ordering of the four interventions.
    values = torch.tensor([[0.05, 0.20], [0.02, 0.30], [0.02, 0.10], [0.07, 0.30]])
    means = values[:, None, None, :].expand(4, 4, 5000, 2)
    shot, read = torch.full((4,), 0.001), torch.full((4,), 0.00002)
    sample = coupled_observation(means, shot, read, torch.Generator().manual_seed(1548))
    torch.testing.assert_close(sample[1, ..., 0], sample[2, ..., 0], rtol=0, atol=0)
    torch.testing.assert_close(sample[1, ..., 1], sample[3, ..., 1], rtol=0, atol=0)
    torch.testing.assert_close(sample.mean((1, 2)), values, atol=0.00045, rtol=0)
    torch.testing.assert_close(sample.var((1, 2)), shot[0] * values + read[0], rtol=0.04, atol=0)
    deterministic = coupled_observation(means, 0 * shot, 0 * read, torch.Generator().manual_seed(2))
    torch.testing.assert_close(deterministic, means)


def test_spectral_training_coordinates_fold_back_to_one_convolution():
    from copy import deepcopy
    from types import SimpleNamespace

    from spectral_stem_training import change_coordinates, condition_spectral_inputs, export_weights

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Conv2d(30, 4, 1)

    torch.manual_seed(13499)
    model = Model()
    original = deepcopy(model)
    ema = deepcopy(model)
    scale = 15.0
    change_coordinates(model, ema, SimpleNamespace(state={}), scale)
    condition_spectral_inputs(model.stem, scale)
    x = torch.randn(2, 30, 7, 9)
    torch.testing.assert_close(model.stem(x), original.stem(x))
    for name, value in export_weights(ema, scale).items():
        torch.testing.assert_close(value, original.state_dict()[name].half())


def test_learned_prox_starts_at_proposal_has_no_bias_at_zero_and_preserves_exact_adc():
    from demosaic.detector_prox import DetectorProx
    from demosaic.sensor_optics import DetectorGrid

    torch.manual_seed(92432)
    torch.set_num_threads(2)
    model = SensorNAF().eval()
    model.detector_prox = DetectorProx()
    colors = torch.stack([color_indices("GRBG"), color_indices("BGGR")])
    proposal = torch.rand(2, 3, 32, 48) * 0.6
    measured = mosaic(proposal, colors)
    raw = measured + 0.05 * torch.randn_like(measured)
    raw[:, :, :3, :3] = 1
    cutoff = torch.full((2, 4, 1, 1), 0.98)
    flow, blur = torch.zeros(2, 4, 32, 48), torch.zeros(2, 3)
    grid = DetectorGrid(raw, colors, flow)
    shot, read = (torch.tensor(v).reshape(2, 1, 1, 1) for v in ([0.001, 0.0], [0.000001, 0.0]))
    span = 0.32 + 8 * model.noise_scale(shot, read)
    context = torch.randn_like(proposal)
    args = (colors, grid, flow, blur, cutoff, span, shot, read)
    z = model.detector_update(proposal, context, raw, *args)
    torch.testing.assert_close(z[0], signed_gat(proposal, shot, read)[0], atol=0, rtol=0)
    sampled = mosaic(z, colors)[1]
    torch.testing.assert_close(sampled[raw[1] < 0.98], raw[1][raw[1] < 0.98], atol=1e-6, rtol=0)
    assert (sampled[raw[1] >= 0.98] >= 0.98 - 1e-6).all()
    z[0].square().mean().backward()
    assert model.detector_prox.update.weight.grad.abs().max() > 0
    torch.nn.init.normal_(model.detector_prox.update.weight, std=0.3)
    # Even trained coefficients cannot create detail from an identically zero innovation.
    z0 = model.detector_update(proposal, context, measured, *args)
    torch.testing.assert_close(z0, signed_gat(proposal, shot, read), atol=1e-7, rtol=0)


def test_green_consensus_retains_opponent_phase_and_reduces_color_noise():
    from demosaic.native_spectrum import spectral_bands

    torch.manual_seed(203402)
    colors = torch.stack([color_indices(p) for p in ("GRBG", "RGGB", "GBRG", "BGGR")])
    axis = torch.arange(160)
    wave = torch.cos((axis[None] * 13 + axis[:, None] * 9) * (2 * torch.pi / 160))
    target = wave * torch.tensor([-0.1, 0.1, -0.1]).reshape(1, 3, 1, 1)
    noise = torch.full((4, 1, 1, 1), 0.025)
    eps = torch.randn(4, 4, 80, 80) * noise
    blank = torch.zeros_like(eps, dtype=torch.bool)
    for window in (16, 64):

        def band(z, gate):
            return spectral_bands(z, colors, blank, noise, window, gate)[..., 32:-32, 32:-32]

        legacy, consensus = band(eps, "two-sided"), band(eps, "green-consensus")
        torch.testing.assert_close(legacy[:, 1], consensus[:, 1], atol=0, rtol=0)
        assert consensus[:, [0, 2]].square().mean() < 0.75 * legacy[:, [0, 2]].square().mean()
        z = mosaic((target + 0.4).expand(4, -1, -1, -1), colors) + eps
        response = band(z, "green-consensus")
        corr = torch.nn.functional.cosine_similarity(
            response.flatten(2), target[..., 32:-32, 32:-32].flatten(2), dim=2
        )
        assert (corr > 0.975).all()


def test_camera_stem_copies_the_full_calibrated_projection_and_starts_at_supplied_optics():
    from demosaic.unified_camera_stem import CameraStemGAT
    from demosaic.unified_gat import LensEncoder

    torch.manual_seed(42824)
    torch.set_num_threads(2)
    m = CameraStemGAT().eval()
    donor = {
        "pretrained_rgb.network." + k: v
        for k, v in m.backbone.state_dict().items()
        if not k.startswith("m_body.nonlocal.")
    }
    weight = torch.randn(64, 21, 1, 1) * 0.01
    bias = torch.randn(64) * 0.001
    donor.update(
        {
            "pretrained_rgb.measurement_adapter.weight": weight,
            "pretrained_rgb.measurement_adapter.bias": bias,
        }
    )
    m.initialize_donors(
        donor, {"lens." + k: v for k, v in LensEncoder(measured_flow=True).state_dict().items()}
    )
    assert torch.count_nonzero(m.stem.weight[:, 21:]) == 0
    z = torch.rand(2, 4, 30, 36) * 0.3
    colors = torch.stack([color_indices("RGGB"), color_indices("GBRG")])
    supplied = torch.randn(2, 4, 60, 72) * 0.3
    known = torch.tensor([0.0, 1.0]).reshape(2, 1, 1, 1)
    with torch.no_grad():
        field, _ = m.lens(z, colors, supplied, known, z.new_full((2, 1, 1, 1), 0.01))
        torch.testing.assert_close(field, supplied * known, atol=0, rtol=0)
        features = torch.randn(2, 47, 9, 7)
        torch.testing.assert_close(
            m.stem(features), torch.nn.functional.conv2d(features[:, :21], weight, bias)
        )
