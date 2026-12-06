import sys
from pathlib import Path

import torch

from demosaic.unified_gat import signed_gat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from unified_factorial_training import coherent_loss, factorial_materials
from unified_frame_training import calibrate_adc


def test_coupled_green_carrier_penalizes_false_signed_color_on_constant_red():
    from coupled_sensor_training import chromatic_transfer_loss

    torch.set_num_threads(2)
    gt = torch.full((4, 3, 64, 64), 0.1)
    signal = 0.02 * torch.cos(torch.arange(64) * 1.1)
    gt[[1, 3], 1] += signal
    zeros = torch.zeros(4)
    batch = dict(target=gt, wb=torch.ones(4, 3), shot=zeros, read=zeros)
    assert chromatic_transfer_loss(gt, batch) == 0
    for sign in (1, -1):
        wrong = gt.clone()
        wrong[[1, 3], 0] += sign * signal
        wrong.requires_grad_()
        loss = chromatic_transfer_loss(wrong, batch)
        assert loss > 0.1
        loss.backward()
        assert torch.isfinite(wrong.grad).all() and wrong.grad[:, 0].abs().max() > 0


def test_teacher_risk_scores_only_registered_sites_on_real_pairs():
    from training_photo_risk import relative_reconstruction_risk

    truth = torch.zeros(2, 3, 64, 64)
    valid = torch.zeros_like(truth, dtype=torch.bool)
    valid[:, 1, ::2] = True
    batch = dict(target=truth, mask=valid, shot=torch.zeros(2), read=torch.zeros(2))
    wrong = torch.where(valid, 0.02, 4.0).requires_grad_()
    loss = relative_reconstruction_risk(wrong, truth, batch)
    assert loss > relative_reconstruction_risk(truth, truth, batch)
    loss.backward()
    assert wrong.grad[valid].abs().max() > 0 and wrong.grad[~valid].abs().max() == 0


def test_teacher_noise_floor_respects_bayer_counts_and_display_jacobian():
    from training_photo_risk import local_mean_variance, relative_reconstruction_risk

    truth = torch.full((1, 3, 48, 48), 0.2)
    batch = dict(
        target=truth,
        mask=None,
        shot=torch.zeros(1),
        read=torch.tensor([0.002]),
        matrix=torch.eye(3)[None],
        wb=torch.ones(1, 3),
    )
    linear = local_mean_variance(batch, 24, display=False)
    torch.testing.assert_close(linear[:, 0], 2 * linear[:, 1])
    slope = (1.055 / 2.4) * truth.pow(1 / 2.4 - 1)
    torch.testing.assert_close(
        local_mean_variance(batch, 24, display=True), linear * slope.square()
    )
    prediction = (truth + 0.0002).requires_grad_()
    original = relative_reconstruction_risk(prediction, truth, batch)
    regular = relative_reconstruction_risk(prediction, truth, batch, noise_floor=True)
    assert (
        torch.autograd.grad(regular, prediction)[0].norm()
        < torch.autograd.grad(original, prediction)[0].norm()
    )
    batch["read"].zero_()
    torch.testing.assert_close(
        relative_reconstruction_risk(prediction, truth, batch, noise_floor=True),
        relative_reconstruction_risk(prediction, truth, batch),
    )


def test_factorial_detector_states_have_shared_optics_and_independent_noise():
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(8920)
    scene = torch.randint(0, 65535, (2, 128, 128, 3), generator=g, dtype=torch.int32)
    b = factorial_materials(scene, 112, g, (0.00045, 4e-7))
    calibrate_adc(b, g, states=4)
    for key in (
        "wb",
        "matrix",
        "colors",
        "sigma",
        "saturation_cutoff",
        "sensor_frame",
        "truth_field",
    ):
        values = b[key].chunk(4)
        for other in values[1:]:
            torch.testing.assert_close(other, values[0], rtol=0, atol=0)
    means = b["detector_expectation"].chunk(4)
    raw = b["raw"].chunk(4)
    outside = means[0] == means[3]
    assert outside.sum() > 512
    assert (raw[0][outside] != raw[3][outside]).float().mean() > 0.5
    gt = signed_gat(b["target"], b["shot"], b["read"])
    assert coherent_loss(gt, b) < 1e-6
    # Substitute the two-family restoration for the blank and both single-direction exposures.
    wrong = gt.chunk(4)[3].repeat(4, 1, 1, 1).requires_grad_()
    loss = coherent_loss(wrong, b)
    assert loss > 0.001
    loss.backward()
    assert wrong.grad.isfinite().all() and wrong.grad.abs().max() > 0


def test_occluded_transfer_penalizes_phase_extension_on_byte_identical_exterior():
    from coupled_sensor_training import occluded_transfer_loss
    from demosaic.cfa import mosaic

    y, x = torch.meshgrid(torch.arange(128), torch.arange(128), indexing="ij")
    first, second = [(1 + (t * (torch.pi / 4)).cos())[None, None] / 2 for t in (y, x)]
    blank = torch.full((1, 3, 128, 128), 0.018)
    tint = torch.tensor([-0.002, 0.003, 0.0])[None, :, None, None]
    active = first * (x < 64) * tint
    continuing = second * 0.002
    truth = torch.cat((blank, blank + active, blank + continuing, blank + active + continuing))
    cols = torch.tensor([[0, 1, 1, 2]]).expand(4, -1)
    b = dict(
        target=truth,
        detector_expectation=mosaic(truth, cols),
        unobstructed_opacity=torch.cat((first, second), 1),
        shot=torch.zeros(4),
        read=torch.full((4,), 3e-6),
    )
    assert occluded_transfer_loss(truth, b) < 1e-8
    bad = truth.clone()
    bad[[1, 3]] += first * tint * (x >= 64)
    bad.requires_grad_(True)
    cost = occluded_transfer_loss(bad, b)
    assert cost > 0.05
    cost.backward()
    assert bad.grad.isfinite().all() and bad.grad[..., 70:76].abs().max() > 0
    # An equal DC offset in the exact exterior has zero covariance with the wire.
    drift = truth.clone()
    drift[[1, 3]] += tint * (x >= 64)
    assert occluded_transfer_loss(drift, b) < 1e-7


def test_optical_intervention_preserves_scene_and_native_ideal_measurement():
    from demosaic.cfa import mosaic
    from paired_optical_training import optical_pair, optical_pair_risk

    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(352)
    scene = torch.randint(0, 30000, (2, 124, 124, 3), generator=g)
    b = optical_pair(scene, 48, g, 0.0, 0.0)
    ideal, aberrated = b["target"].chunk(2)
    assert torch.equal(ideal, aberrated)
    assert torch.equal(mosaic(ideal, b["colors"][:2]).clamp_min(0), b["detector_expectation"][:2])
    assert b["truth_field"][:2].count_nonzero() == 0 and b["sigma"][:2].count_nonzero() == 0
    assert torch.equal(b["colors"][:2], b["colors"][2:])
    assert optical_pair_risk(b["target"], b) == 0
    wrong = b["target"].clone()
    wrong[2:, 0, 20:24, 20:25] += 0.1
    wrong.requires_grad_()
    risk = optical_pair_risk(wrong, b)
    risk.backward()
    assert risk > 0 and wrong.grad[2:].abs().max() > 0
    assert torch.isfinite(wrong.grad).all() and wrong.grad[:2].count_nonzero() == 0


def test_shaded_synthetic_edge_penalizes_false_shoulders_but_preserves_true_relief():
    import torch
    from paired_optical_training import optical_envelope_risk, optical_pair
    from demosaic.unified_gat import signed_gat

    gen = torch.Generator().manual_seed(6104)
    src = torch.randint(400, 35000, (1, 132, 132, 3), generator=gen)
    batch = optical_pair(src, 64, gen, 0.0002, 1e-6, shaded=True)
    assert batch["shaded_boundary"] and batch["raw"].shape == (2, 4, 32, 32)
    truth = signed_gat(batch["target"], batch["shot"], batch["read"])
    assert torch.equal(truth[0], truth[1])
    assert optical_envelope_risk(truth, batch) == 0
    estimate = truth.clone()
    estimate[..., 21:24, 16:49] += 0.4
    estimate[..., 27:29, 16:49] -= 0.2
    estimate.requires_grad_()
    loss = optical_envelope_risk(estimate, batch)
    assert loss > 0
    loss.backward()
    assert estimate.grad[..., 21:24, 16:49].mean() > 0


def test_material_shape_penalizes_false_dark_cell_interiors():
    from coupled_sensor_training import material_shape_risk
    from demosaic.unified_gat import signed_gat
    import torch

    edge = torch.zeros(1, 3, 64, 64)
    edge[..., 12::9] = 0.015
    latent = torch.cat((torch.zeros_like(edge), edge, torch.zeros_like(edge), edge)) + 0.035
    b = dict(target=latent, shot=torch.full((4,), 0.001), read=torch.full((4,), 1e-5))
    z = signed_gat(latent, b["shot"], b["read"])
    assert material_shape_risk(z, b) < 1e-8
    wrong = latent.clone()
    wrong[1::2, :, :, 15::9] -= 0.006
    cost = material_shape_risk(signed_gat(wrong, b["shot"], b["read"]), b)
    assert cost > 0.01


def test_independent_variance_risk_excludes_common_scene_detail_and_saturated_measurements():
    from training_photo_risk import repeat_variance_risk

    torch.manual_seed(3102)
    target = torch.rand(1, 3, 64, 64).expand(2, -1, -1, -1) * 0.15
    batch = dict(
        target=target,
        raw=torch.full((2, 4, 32, 32), 0.1),
        shot=torch.zeros(2),
        read=torch.full((2,), 1e-5),
        saturation_cutoff=0.99,
    )
    model = target + torch.randn_like(target) * 0.003
    z = signed_gat(model, batch["shot"], batch["read"]).requires_grad_()
    teacher = target + 0.35 * (model - target)
    risk = repeat_variance_risk(z, teacher, batch)
    assert torch.isfinite(risk) and risk > 0
    assert torch.isfinite(torch.autograd.grad(risk, z)[0]).all()
    common = torch.rand_like(target[:1]) * 0.2
    shifted = signed_gat(model + common, batch["shot"], batch["read"])
    torch.testing.assert_close(repeat_variance_risk(shifted, teacher + common, batch), risk)
    less = signed_gat(teacher, batch["shot"], batch["read"])
    assert repeat_variance_risk(less, model, batch) == 0
    batch["raw"][0].fill_(1.0)
    assert repeat_variance_risk(z, teacher, batch) == 0


def test_photographic_materials_have_real_texture_and_exact_occlusion():
    from photographic_material_training import photographic_materials
    from coupled_sensor_training import material_shape_risk

    g = torch.Generator().manual_seed(825734)
    photos = torch.randint(0, 65535, (4, 160, 160, 3), generator=g, dtype=torch.int32)
    b = photographic_materials(photos, 80, g, (0.0007, 1.4e-6))
    texture_off, texture_on, occluded_off, occluded_on = b["target"].chunk(4)
    assert (texture_on - texture_off).abs().mean() > 1e-5
    # The foreground exposure is identical on either print in the covered region.
    delta = (occluded_on - occluded_off).abs().amax(1)
    assert (delta == 0).float().mean() > 0.2
    assert (delta > 1e-4).float().mean() > 0.1
    for key in ("colors", "field", "truth_field", "sensor_frame", "wb", "matrix", "sigma"):
        for v in b[key].chunk(4)[1:]:
            torch.testing.assert_close(v, b[key].chunk(4)[0])
    z = signed_gat(b["target"], b["shot"], b["read"]).detach().requires_grad_(True)
    loss = material_shape_risk(z, b)
    assert loss < 1.0e-4
    assert torch.isfinite(torch.autograd.grad(loss, z)[0]).all()


def test_optical_teacher_gets_each_exposures_psf_even_if_student_prior_is_missing():
    from unittest.mock import Mock
    from unified_wide_training import teach

    batch = dict(
        raw=torch.zeros(2, 4, 8, 8),
        shot=torch.ones(2),
        read=torch.zeros(2),
        colors=torch.tensor([[0, 1, 1, 2], [2, 1, 1, 0]]),
        wb=torch.ones(2, 3),
        matrix=torch.eye(3).expand(2, -1, -1),
        truth_field=torch.zeros(2, 4, 16, 16),
        sigma=torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.6, 0.8]]),
        blur_prior=torch.full((2, 3), -1.0),
    )
    mentor = Mock(return_value=torch.ones(2, 3, 16, 16))
    teach(mentor, batch, optical=True, calibrated_psf=True)
    assert mentor.call_args.kwargs["blur_sigma"] is batch["sigma"]
    assert mentor.call_args.kwargs["lens_offsets"] is batch["truth_field"]
    teach(mentor, batch, optical=True)
    assert list(mentor.call_args.kwargs) == ["lens_offsets"]
    teach(mentor, batch, optical=False, calibrated_psf=True)
    assert not mentor.call_args.kwargs


def test_continuous_noise_separates_read_electrons_from_sensor_gain_and_retains_anchors():
    from naf_sensor_training import continuous_sensor_profile
    from unified_training_data import PROFILES
    import numpy as np

    assert continuous_sensor_profile(0, 71) == (0.0, 0.0)
    for index in range(1, len(PROFILES)):
        rows = [continuous_sensor_profile(index, s) for s in range(256)]
        assert 50 < rows.count(PROFILES[index]) < 120
        assert rows == [continuous_sensor_profile(index, s) for s in range(256)]
        shot, read = np.array([v for v in rows if v != PROFILES[index]]).T
        electrons = np.sqrt(read) / shot
        assert shot.min() < PROFILES[index][0] < shot.max()
        assert 0.7 <= electrons.min() < 0.95 and 4.75 < electrons.max() <= 5.0
        assert abs(np.corrcoef(shot, electrons)[0, 1]) < 0.25


def test_four_translated_exposures_preserve_signed_direction_and_flat_null():
    from phase_exposure_training import (
        phase_response,
        translated_exposures,
        translation_differences,
    )
    from demosaic.unified_gat import signed_gat

    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(78139)
    y, x = torch.meshgrid(torch.arange(148), torch.arange(156), indexing="ij")
    texture = 0.4 + 0.15 * torch.cos(0.7 * x + 0.31 * y) + 0.10 * torch.sin(0.46 * y)
    sources = (texture[None, ..., None].expand(2, -1, -1, 3) * 65535).int().clone()
    sources[1] = 18000
    batch = translated_exposures(sources, 72, generator, (0.0003, 1e-7))
    assert batch["translated_exposures"] and batch["raw"].shape == (8, 4, 36, 36)
    batch["saturation_cutoff"] = torch.ones(8, 4, 1, 1)
    truth = batch["target"]
    shot, read = batch["shot"], batch["read"]
    x_shift, y_shift = translation_differences(truth)
    assert x_shift[0].abs().max() > 1e-5 and y_shift[0].abs().max() > 1e-5
    assert torch.count_nonzero(x_shift[1]) == torch.count_nonzero(y_shift[1]) == 0
    exact = phase_response(signed_gat(truth, shot, read), batch)
    assert exact < 1e-7
    reversed_truth = torch.cat(truth.chunk(4)[::-1]).requires_grad_()
    loss = phase_response(signed_gat(reversed_truth, shot, read), batch)
    assert loss > 0.1
    loss.backward()
    assert torch.isfinite(reversed_truth.grad).all()


def test_block_color_risk_respects_registered_sites_and_leaves_zero_mean_detail_alone():
    from training_photo_risk import block_color_energy

    indices = torch.arange(64)
    phase = (indices[:, None] % 2) * 2 + indices[None, :] % 2
    # The reference can use a different CFA from the observation after registration.
    mask = torch.stack((phase == 3, (phase == 1) | (phase == 2), phase == 0))[None]
    sign = ((indices // 2) % 2 * 2 - 1).float()
    detail = sign.expand(1, 3, 64, 64).clone().requires_grad_()
    error, density = block_color_energy(detail, mask)
    torch.testing.assert_close(error, density)
    cast = torch.tensor([1.0, -1.0, 1.0]).reshape(1, 3, 1, 1).expand_as(detail)
    color, _ = block_color_energy(cast, mask)
    torch.testing.assert_close(color, 5 * density)
    neutral, _ = block_color_energy(torch.ones_like(cast), mask)
    torch.testing.assert_close(neutral, 3 * density)
    contaminated = torch.where(mask, cast, 1000)
    torch.testing.assert_close(block_color_energy(contaminated, mask)[0], color)
    error.sum().backward()
    assert torch.isfinite(detail.grad).all() and torch.count_nonzero(detail.grad[~mask]) == 0
    missing, count = block_color_energy(cast, torch.zeros_like(mask))
    assert not missing.any() and not count.any()
    torch.testing.assert_close(block_color_energy(detail, None)[0], torch.ones_like(error))


def test_two_calibrated_psfs_share_every_detector_code_and_retain_distinct_exact_targets():
    from paired_optical_training import calibrated_psf_response, optical_pair

    g = torch.Generator().manual_seed(45912)
    photo = torch.randint(0, 65536, (2, 144, 144, 3), dtype=torch.int32, generator=g)
    b = optical_pair(photo, 64, g, 0.0003, 1e-7, shaded=True, shared_psf=True)
    calibrate_adc(b, g, states=2)
    for key in (
        "raw",
        "saturation_cutoff",
        "detector_expectation",
        "field",
        "truth_field",
        "sensor_frame",
        "available",
        "colors",
        "wb",
        "matrix",
    ):
        a, c = b[key].chunk(2)
        torch.testing.assert_close(a, c, atol=0, rtol=0)
    assert not b["sigma"][:2].any() and (b["sigma"][2:] > 0).all()
    torch.testing.assert_close(b["blur_prior"], b["sigma"])
    soft, sharp = b["target"].chunk(2)
    assert (soft - sharp).abs().mean() > 1e-5
    z = signed_gat(b["target"], b["shot"], b["read"])
    exact = calibrated_psf_response(z, b)
    repeated = torch.cat([z[:2], z[:2]]).requires_grad_()
    loss = calibrated_psf_response(repeated, b)
    assert exact < 1e-7 and loss > 0.05
    loss.backward()
    assert torch.isfinite(repeated.grad).all() and repeated.grad.abs().sum() > 0


def test_calibrating_psf_preserves_raw_to_ema_offset_and_other_adam_slots(tmp_path):
    import copy

    import pytest
    from safetensors.torch import save_file
    from psf_initialization import initialize_psf_channels

    model = torch.nn.Module()
    model.backbone = torch.nn.Module()
    optics = model.backbone.optical_conditioning = torch.nn.Module()
    for key in ("half_scale", "quarter_scale"):
        optics.add_module(key, torch.nn.Conv2d(9, 4, 1, bias=False))
    opt = torch.optim.AdamW(model.parameters(), amsgrad=True)
    sum(v.square().sum() for v in model.parameters()).backward()
    opt.step()
    ema = copy.deepcopy(model)
    payload, before = {}, {}
    for name, w in model.named_parameters():
        avg = ema.get_parameter(name)
        avg.data.add_(0.05)
        key = name.removesuffix(".weight")
        original = avg[:, 6:].detach().half().contiguous()
        payload[key + ".initial"] = original
        payload[key + ".fitted"] = original + 0.125
        before[name] = (w.detach().clone(), avg.detach().clone(), copy.deepcopy(opt.state[w]))
    path = tmp_path / "psf.safetensors"
    save_file(payload, path, metadata={"parent_state_sha256": "parent"})
    with pytest.raises(ValueError, match="different training state"):
        initialize_psf_channels(model, ema, opt, path, "another parent")
    initialize_psf_channels(model, ema, opt, path, "parent")
    for name, w in model.named_parameters():
        old, average, moments = before[name]
        key = name.removesuffix(".weight")
        delta = payload[key + ".fitted"].float() - payload[key + ".initial"].float()
        assert torch.equal(w[:, :6], old[:, :6])
        assert torch.equal(ema.get_parameter(name)[:, :6], average[:, :6])
        torch.testing.assert_close(w[:, 6:], old[:, 6:] + delta)
        torch.testing.assert_close(ema.get_parameter(name)[:, 6:], average[:, 6:] + delta)
        assert torch.equal(opt.state[w]["step"], moments["step"])
        for slot in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            assert torch.equal(opt.state[w][slot][:, :6], moments[slot][:, :6])
            assert torch.count_nonzero(opt.state[w][slot][:, 6:]) == 0


def test_paired_read_keeps_photons_fixed_and_preserves_noise_variance():
    from training_photo_risk import repeat_photo, read_response_risk

    target = torch.full((2, 3, 128, 128), 0.1)
    batch = dict(
        target=target,
        colors=torch.tensor([[0, 1, 1, 2]] * 2),
        shot=torch.full((2,), 0.001),
        read=torch.tensor([0.0, 4e-6]),
        domain="photo",
        mask=None,
    )
    b = repeat_photo(batch, torch.Generator().manual_seed(172), paired_read=True)
    raw = b["raw"]
    assert torch.equal(raw[0], raw[1])
    assert 7.4e-6 < (raw[2] - raw[3]).var().item() < 8.6e-6
    assert 0.000095 < raw[2].var().item() < 0.000114
    rgb = b["target"].clone()
    delta = torch.nn.functional.interpolate((raw[2:3, :1] - raw[3:4, :1]), scale_factor=2)
    rgb[2] += delta[0]
    rgb[3] -= delta[0]
    truth = b["target"]
    correct = read_response_risk(signed_gat(truth, b["shot"], b["read"]), truth, b)
    pred = signed_gat(rgb, b["shot"], b["read"]).requires_grad_()
    wrong = read_response_risk(pred, truth, b)
    assert wrong > correct
    wrong.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[2:].abs().max() > 0


def test_optical_profile_respects_embossed_shading_and_detects_ringing():
    from paired_optical_training import optical_profile_risk

    x = torch.linspace(0, 1, 80)
    foundation = 0.15 + 0.3 * x
    relief = foundation + 0.12 * torch.exp(-((x - 0.48) / 0.035).square())
    clean = relief.expand(2, 3, 80, -1).clone()
    shot, read = torch.full((2,), 0.0005), torch.full((2,), 1e-6)
    batch = dict(target=clean, shot=shot, read=read)
    exact = optical_profile_risk(signed_gat(clean, shot, read), batch)
    assert exact < 1e-7
    faulty = clean.clone()
    faulty[1, :, :, 36:46:2] += 0.12
    z = signed_gat(faulty, shot, read).requires_grad_()
    wrong = optical_profile_risk(z, batch)
    assert wrong > exact + 0.05
    wrong.backward()
    assert torch.isfinite(z.grad).all() and z.grad[1].abs().max() > 0
    ramp = foundation.expand_as(clean)
    translated = ramp + 0.02
    assert optical_profile_risk(signed_gat(translated, shot, read), dict(batch, target=ramp)) < 1e-7


def test_psf_support_follows_detail_and_leaves_ca_coordinates_alone():
    from demosaic.optical_conditioning import measured_psf_support, optical_coordinates

    g = torch.Generator().manual_seed(717)
    shot, read = torch.tensor([0.0002])[:, None, None, None], torch.tensor(2e-6)
    raw = torch.full((1, 4, 64, 64), 0.12)
    flat = torch.poisson(raw / shot, generator=g) * shot
    flat += read.sqrt() * torch.randn(flat.shape, generator=g)
    stripe = flat.clone()
    stripe[:, 0, :, ::2] += 0.12
    a, b = (measured_psf_support(x, shot, read) for x in (flat, stripe))
    assert a[..., 6:-6, 6:-6].mean() < 0.04
    assert b[..., 6:-6, 6:-6].mean() > 0.95
    for dc in (-0.04, 0.0, 1.0):
        out = measured_psf_support(torch.full_like(raw, dc), shot * 0, read * 0)
        assert torch.isfinite(out).all() and not out.any()
    split = torch.full_like(raw, 0.03)
    split[..., 32:] = 0.4
    edge = measured_psf_support(split, shot * 0, read * 0)
    assert not edge[..., :28].any() and not edge[..., 36:].any()
    assert (edge[..., 28:36] > 0.99).all()
    torch.testing.assert_close(
        b[..., 12:-12, 12:-12],
        measured_psf_support(stripe[..., 8:-8, 8:-8], shot, read)[..., 4:-4, 4:-4],
        rtol=0,
        atol=0,
    )
    flow = torch.randn((1, 4, 32, 32), generator=g)
    sigma = torch.tensor([0.1, 0.5, 1.5]).view(1, 3, 1, 1)
    base = optical_coordinates(flow, sigma)
    suppressed = optical_coordinates(flow, sigma, torch.zeros_like(a))
    assert torch.equal(base[:, :6], suppressed[:, :6]) and not suppressed[:, 6:].any()
    assert torch.equal(optical_coordinates(flow, sigma * 0), optical_coordinates(flow, sigma * 0, b))
