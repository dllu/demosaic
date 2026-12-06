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

    model = NoiseAnchor().to(memory_format=torch.channels_last)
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


def test_spatial_detector_innovation_cannot_populate_a_distant_patch():
    from demosaic.detector_prox import DetectorProx

    torch.manual_seed(43382)
    block = DetectorProx().eval()
    torch.nn.init.normal_(block.update.weight, std=0.05)
    raw = torch.full((1, 4, 15, 19), 0.13)
    rgb = torch.full((1, 3, 30, 38), 0.13)
    innovation = torch.zeros_like(raw)
    innovation[:, 2, 7, 10] = -0.005
    shot, read, span = (torch.tensor(v).view(1, 1, 1, 1) for v in (0.001, 1e-6, 0.4))
    z = block(
        rgb,
        innovation,
        raw,
        torch.zeros_like(raw, dtype=torch.bool),
        color_indices("BGGR")[None],
        span,
        shot,
        read,
        torch.randn_like(rgb),
        torch.zeros(1, 4, 30, 38),
        torch.zeros(1, 3),
    )
    delta = z - signed_gat(rgb, shot, read)
    assert delta[..., 10:20, 16:26].abs().max() > 0
    delta[..., 10:20, 16:26] = 0
    assert torch.count_nonzero(delta) == 0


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


def test_camera_photometric_coordinates_depend_only_on_noise_and_survive_export(tmp_path):
    import hashlib
    import json

    from safetensors.torch import save_file

    from demosaic.unified_camera_stem import CameraStemGAT
    from demosaic.unified_inference import load_unified

    m = CameraStemGAT().eval()
    knots = [[0, -0.015, 0.65], [0.01, -0.012, 0.7], [0.06, -0.045, 1.1]]
    m.set_radiometry(knots)
    noise = torch.tensor([0.005, 0.06, 0.2]).reshape(-1, 1, 1, 1)
    black, width = m.photometric_coordinates(noise)
    torch.testing.assert_close(black.flatten(), torch.tensor([-0.0135, -0.045, -0.045]))
    torch.testing.assert_close(width.flatten(), torch.tensor([0.675, 1.1, 1.6]))
    path = tmp_path / "calibrated.safetensors"
    save_file(
        {k: v.half().contiguous() for k, v in m.state_dict().items()},
        str(path),
        metadata={
            "architecture": "CameraStemGAT",
            "step": "0",
            "weights": "EMA donor initialization",
            "sensor_radiometry": json.dumps(knots),
            "adc_projection": "registered",
            "color_gate": "green-consensus",
            "donor": "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09",
        },
    )
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    loaded = load_unified(path, digest, "cpu")[0]
    assert loaded.project_noiseless
    torch.testing.assert_close(loaded.radiometry, m.radiometry)
    # Measured exposure changes elsewhere in the tile must not renormalize the input stem.
    signal = torch.rand(1, 4, 26, 30).repeat(2, 1, 1, 1) * 0.12
    signal[1, :, -3:, -3:] = 1.0
    loaded.set_noise(0.001, 0.000002)
    captured = []
    hook = loaded.stem.register_forward_pre_hook(lambda layer, args: captured.append(args[0]))
    with torch.inference_mode():
        loaded(signal, None, color_indices("RGGB"), lens_offsets=signal.new_zeros(2, 4, 52, 60))
    hook.remove()
    torch.testing.assert_close(
        captured[0][0, :21, 5:12, 5:12], captured[0][1, :21, 5:12, 5:12], atol=0, rtol=0
    )


def test_training_detector_tails_preserve_adc_and_share_changes_across_counterfactuals():
    from sensor_tail_training import SensorTailCalibration

    side = {"probability": 0.03, "quantiles": [5, 6, 9]}
    cal = SensorTailCalibration({"negative": side, "positive": side}, "cpu")
    raw = torch.full((4, 4, 96, 96), 0.02)
    raw[..., -10:] = 0.4
    args = {
        "domain": "factorial",
        "detector_expectation": raw,
        "raw": raw.clone(),
        "shot": torch.full((4,), 1e-4),
        "read": torch.full((4,), 1e-7),
    }
    gen = torch.Generator().manual_seed(4891)
    before = gen.get_state()
    cal.apply(args, gen)
    assert torch.equal(gen.get_state(), before)
    assert (args["raw"] == args["raw"][:1]).all()
    assert torch.equal(args["raw"][..., -10:], raw[..., -10:])
    delta = args["raw"][0, ..., :-10] - raw[0, ..., :-10]
    for sign in (-1, 1):
        assert abs((delta * sign > 0).float().mean().item() - 0.03) < 0.005
    args.update(shot=torch.zeros(4), read=torch.zeros(4), raw=raw.clone())
    cal.apply(args, gen)
    assert torch.equal(args["raw"], raw)


def test_registered_adc_is_censored_and_skips_stochastic_exposures():
    from demosaic.cfa import mosaic
    from demosaic.noiseless_optics import noiseless_projection

    torch.manual_seed(123)
    proposal = torch.rand(3, 3, 18, 22)
    colors = torch.stack([color_indices(p) for p in ("RGGB", "BGGR", "GRBG")])
    raw = mosaic(proposal, colors).clone()
    raw[0] *= 0.73
    raw[1:] = 0.09
    raw[0, 2:, 3, 5] = 0.65
    wb = torch.ones(3, 3)
    flow = torch.zeros(3, 4, 18, 22)
    blur = torch.zeros(3, 3, 1, 1)
    cutoff = torch.tensor([1.0, 1.0, 0.64999, 0.64999]).reshape(1, 4, 1, 1)
    shot = torch.tensor([0.0, 0.001, 0.0]).reshape(3, 1, 1, 1)
    read = torch.tensor([0.0, 0.0, 0.00001]).reshape_as(shot)
    proposal.requires_grad_()
    result = noiseless_projection(proposal, raw, colors, wb, flow, blur, cutoff, shot, read)
    torch.testing.assert_close(result[1:], proposal[1:], atol=0, rtol=0)
    observed = mosaic(result, colors)[0]
    valid = (raw[0] < cutoff[0]) & (raw[0] > 1 / 65535)
    torch.testing.assert_close(observed[valid], raw[0][valid], atol=3e-6, rtol=1e-6)
    assert (observed[~valid] >= cutoff[0].expand_as(observed)[~valid] - 3e-6).all()
    result.square().mean().backward()
    assert torch.isfinite(proposal.grad).all()


def test_coherent_coordinates_preserve_detector_identity_and_clipping():
    from demosaic.cfa import mosaic
    from demosaic.spectral_coordinates import LinearSpectrumCoordinates
    from demosaic.unified_gat import signed_gat

    torch.manual_seed(433)
    net = LinearSpectrumCoordinates()
    raw = torch.rand(2, 4, 40, 48) * 0.04
    phases = torch.stack((color_indices("GBRG"), color_indices("BGGR")))
    field = raw.new_zeros(2, 4, 80, 96)
    shot = raw.new_tensor([0.0, 0.00025]).reshape(-1, 1, 1, 1)
    read = raw.new_tensor([0.0, 0.000001]).reshape_as(shot)
    cutoff = raw.new_tensor([0.02, 0.035, 0.03, 0.025]).reshape(1, 4, 1, 1)
    signal, _ = net.separate(raw, phases, shot, read)
    residual, z, limit, restored_band, cues = net(
        raw, phases, field, cutoff, shot, read, (shot + read).sqrt()
    )
    torch.testing.assert_close(residual[1] + mosaic(signal, phases)[1], raw[1])
    assert torch.equal(raw >= cutoff, residual >= limit)
    torch.testing.assert_close(residual[0], raw[0], atol=0, rtol=0)
    assert not restored_band[0].count_nonzero()
    assert not cues[0].count_nonzero()
    assert cues.shape == (2, 9, 80, 96)
    torch.testing.assert_close(signed_gat(z, shot, read, inverse=True), residual)
    (z.square().mean() + restored_band.square().mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_photographic_risk_uses_independent_reads_of_the_same_camera_scene():
    from training_photo_risk import repeat_photo, repeat_risk
    from unified_frame_training import calibrate_adc

    gen = torch.Generator().manual_seed(971)
    target = torch.rand(2, 3, 36, 38, generator=gen) * 0.3
    colors = torch.stack([color_indices("BGGR"), color_indices("RGGB")])
    source = dict(
        domain="photo",
        mask=None,
        target=target,
        raw=mosaic(target, colors),
        colors=colors,
        wb=torch.ones(2, 3),
        matrix=torch.eye(3).expand(2, 3, 3),
        shot=torch.tensor([0.0, 0.002]),
        read=torch.tensor([0.0, 5e-6]),
    )
    batch = repeat_photo(source, gen)
    calibrate_adc(batch, gen, repeated=True)
    for key in ("target", "colors", "wb", "matrix", "saturation_cutoff"):
        torch.testing.assert_close(batch[key][::2], batch[key][1::2], atol=0, rtol=0)
    torch.testing.assert_close(batch["raw"][0], batch["raw"][1], atol=0, rtol=0)
    assert (batch["raw"][2] != batch["raw"][3]).float().mean() > 0.97
    truth = signed_gat(batch["target"], batch["shot"], batch["read"])
    prediction = (truth + 0.002).requires_grad_()
    err = repeat_risk(prediction, batch)
    assert err > repeat_risk(truth, batch)
    err.backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.abs().sum() > 0


def test_green_carrier_is_subtracted_at_displaced_detector_sites():
    from demosaic.sensor_optics import DetectorGrid
    from demosaic.spectral_coordinates import LinearSpectrumCoordinates

    class KnownCarrier(LinearSpectrumCoordinates):
        def separate(self, raw, colors, shot, read, *, grid):
            assert grid is not None
            return band, band

    y, x = torch.meshgrid(torch.arange(52), torch.arange(60), indexing="ij")
    band = (0.017 * torch.cos(0.74 * x + 0.22 * y))[None, None].expand(1, 3, -1, -1)
    colors = color_indices("GRBG")[None]
    flow = torch.zeros(1, 4, 52, 60)
    flow[:, 0], flow[:, 1], flow[:, 2] = 1.6 + x / 300, -0.3, -1.4
    base = torch.full((1, 4, 26, 30), 0.025)
    grid = DetectorGrid(base, colors, flow)
    raw = base + grid.project(band)
    shot, read = base.new_full((1, 1, 1, 1), 0.0004), base.new_full((1, 1, 1, 1), 1e-6)
    cutoff = torch.full_like(shot, 0.03)
    model = KnownCarrier(green_reference=True)
    residual, _, new_cutoff, restored, _ = model(
        raw, colors, flow, cutoff, shot, read, (shot + read).sqrt()
    )
    torch.testing.assert_close(restored, band)
    torch.testing.assert_close(residual, base)
    assert torch.equal(raw >= cutoff, residual >= new_cutoff)
    assert (grid.project(band) - mosaic(band, colors)).abs().max() > 0.01


def test_paired_gradient_balance_preserves_descent_and_missing_branches():
    from paired_gradient_training import balance_accumulation

    shared = torch.nn.Parameter(torch.zeros(2))
    inactive = torch.nn.Parameter(torch.zeros(1))
    head = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([shared, inactive, head], lr=0.01, betas=(0.9, 0.5), eps=1e-8)
    optimizer.state[shared].update(step=torch.tensor(1.0), exp_avg_sq=torch.tensor([0.5, 4.5]))
    first_grad = torch.tensor([8.0, -3.0])
    second_grad = torch.tensor([-2.0, 7.0])
    first = {shared: first_grad.clone(), inactive: None, head: torch.tensor([1000.0])}
    shared.grad = second_grad.clone()
    norms, w = balance_accumulation(optimizer, first, {head})
    metric = torch.tensor([1.0, 1 / 3])
    torch.testing.assert_close(
        norms, torch.stack([(g.square() * metric).sum().sqrt() for g in (first_grad, second_grad)])
    )
    direction = shared.grad * metric
    assert first_grad @ direction > 0 and second_grad @ direction > 0
    torch.testing.assert_close(head.grad, torch.tensor([1000.0]) * w)
    assert inactive.grad is None


def test_exposure_bracket_constrains_same_physical_scene_in_both_readings():
    from training_photo_risk import bracket_risk, repeat_photo

    gen = torch.Generator().manual_seed(610)
    x = torch.rand(2, 3, 48, 48, generator=gen) * 0.3
    colors = torch.stack([color_indices("GBRG"), color_indices("GRBG")])
    b = repeat_photo(
        dict(
            domain="photo",
            mask=None,
            target=x,
            raw=mosaic(x, colors),
            colors=colors,
            shot=torch.full((2,), 0.001),
            read=torch.full((2,), 1e-5),
        ),
        gen,
        bracket=True,
    )
    b["saturation_cutoff"] = 1 - 0.5 / 65535
    ratio = b["exposure_ratio"][1::2, None, None, None]
    torch.testing.assert_close(b["target"][::2] * ratio, b["target"][1::2])
    truth = signed_gat(b["target"], b["shot"], b["read"])
    assert bracket_risk(truth, b) < 1e-8
    estimate = truth.clone()
    estimate[1::2] += 0.03
    estimate.requires_grad_()
    loss = bracket_risk(estimate, b)
    assert loss > 0.01
    loss.backward()
    assert torch.isfinite(estimate.grad).all()


def test_electron_origin_transports_centered_gat_on_batched_detector_profiles():
    from demosaic.unified_camera_stem import CameraStemGAT
    from demosaic.unified_gat import signed_gat

    m = CameraStemGAT()
    m.set_radiometry([[0.0, -0.03, 0.61], [0.1, -0.14, 1.0]])
    profiles = [[0.0002, 4e-8], [0.002, 16e-6]]
    m.set_electron_anchors(profiles)
    shot = torch.tensor([0.0, 0.0, 0.0002, 0.002, 0.002]).reshape(-1, 1, 1, 1)
    read = torch.tensor([0.0, 0.0003, 4e-8, 16e-6, 81e-6]).reshape_as(shot)
    noise = m.noise_scale(shot, read)
    black, span = m.exposure_coordinates(shot, read, noise)
    old_black, old_span = m.photometric_coordinates(noise)
    torch.testing.assert_close(black[:4], old_black[:4])
    torch.testing.assert_close(span[:4], old_span[:4])
    # Adding a read pedestal to both signal and reference leaves the same
    # dimensionless uncentered square root, including its negative branch.
    a, b, b0 = shot[-1:], read[-1:], read[-2:-1]
    linear = torch.tensor([-.09, -.004, 0., .025, .7]).reshape(1, 1, 1, -1)
    z = signed_gat(linear, a, b)
    z0 = signed_gat(linear + (b - b0) / a, a, b0)
    torch.testing.assert_close((z - black[-1:]) / span[-1:], (z0 - black[-2:-1]) / span[-2:-1])


def test_exported_attention_preserves_small_residuals_on_float_body_skip():
    from benchmark_naf_engine import StaticAttention
    from demosaic.unified_frame import WindowAttention

    torch.manual_seed(4811)
    source = WindowAttention(channels=16, width=8, heads=2).eval()
    torch.nn.init.normal_(source.project.weight, std=0.0004)
    static = StaticAttention(source, side=8)
    features = torch.randn(1, 16, 8, 8).bfloat16()
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        native = source(features.float()) - features.float()
        residual = static.residual(features).float()
        rounded = (static(features) - features).float()
    assert native.square().mean() > 0
    assert (residual - native).square().mean() < (rounded - native).square().mean() * 0.01
