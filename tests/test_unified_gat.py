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
    handle = model.backbone.m_tail.register_forward_hook(lambda *args: calls.append(True))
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
        metadata={
            "architecture": "UnifiedPhysicsGAT",
            "weights": "EMA",
            "step": "21",
            "coordinates": "noise-scaled",
            "donor": "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09",
        },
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


def test_diffraction_prior_and_aperture_receipt_agree_across_modes(monkeypatch):
    import subprocess

    from demosaic import optical_calibration
    from demosaic.lateral_ca import RadialCA
    from demosaic.unified_inference import camera_blur

    zero = RadialCA((0, 1), (0, 0), (0, 0))
    monkeypatch.setattr(optical_calibration, "embedded_field", lambda *args: (zero, "test"))
    monkeypatch.setattr(optical_calibration, "registration_patches", lambda *args: [[], []])
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: '[{"Model":"GFX100S","FNumber":4.0}]'
    )
    sigma, prior = camera_blur("example.raf")
    _, calibration = optical_calibration.capture_calibration(
        "example.raf", np.zeros((32, 32)), "RGGB", 0, 0, zero
    )
    assert calibration["f_number"] == prior["f_number"] == 4.0
    assert calibration["diffraction_sigma_rgb_pixels"] == sigma
    assert sigma[0] > sigma[1] > sigma[2] > 0


def test_native_skip_signed_sites_and_clipping_bits():
    from demosaic.cfa import PATTERNS, color_indices, mosaic

    model = UnifiedGAT().eval()
    raw = torch.rand(4, 4, 13, 17) * 1.05 - 0.025
    raw[0, 1, 5, 6] = 1.0
    colors = torch.stack([color_indices(pattern) for pattern in PATTERNS])
    model.set_noise(0.0, 0.0)
    inputs = []
    hook = model.condition.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    with torch.no_grad():
        model.backbone.m_tail.weight.zero_()
        restored, aux = model(
            raw, None, colors, return_aux=True, blur_sigma=torch.tensor([0.8, 0.6, 0.4])
        )
    hook.remove()
    torch.testing.assert_close(restored, aux["anchor"])
    torch.testing.assert_close(mosaic(restored, colors), raw, atol=2e-6, rtol=0)
    assert torch.equal(inputs[0][:, 8:12], (raw >= 1 - 1e-6).float())
    torch.testing.assert_close(
        inputs[0][:, 20:23].mean((-1, -2)), torch.tensor([[0.4, 0.3, 0.2]]).expand(4, -1)
    )
    assert sum(p.numel() for p in model.parameters()) == 32951623


def test_censored_sensor_tail_is_finite_and_one_sided():
    from train_unified_gat import censored_loss
    from demosaic.cfa import color_indices

    raw = torch.ones(2, 4, 16, 16)
    data = dict(
        raw=raw,
        colors=color_indices("RGGB").expand(2, -1),
        sigma=torch.zeros(2, 3),
        truth_field=torch.zeros(2, 4, 32, 32),
        shot=torch.tensor([0.0, 1e-7]),
        read=torch.zeros(2),
    )
    x = torch.full((2, 3, 32, 32), 0.05, requires_grad=True)
    loss = censored_loss(x, data)
    loss.backward()
    assert torch.isfinite(loss) and x.grad.isfinite().all() and x.grad.min() < 0
    assert censored_loss(torch.full_like(x, 1.08), data) < loss
    data["shot"].zero_()
    near_white = torch.full_like(x, 0.99992)
    assert censored_loss(near_white, data) > 0
    data["white_cutoff"] = torch.full((2, 1, 1, 1), 1 - 0.5 / (4095 * 0.95))
    assert censored_loss(near_white, data) == 0
    data["raw"].fill_(0.98)
    assert censored_loss(x, data) == 0


def test_training_lens_shares_geometry_and_preserves_flat_radiance():
    from unified_training_optics import training_lens

    gen = torch.Generator().manual_seed(221)
    warp, correction, available = training_lens(5, 17, gen, device="cpu", pairs=True)
    levels = torch.rand(5, 3, 1, 1, generator=gen).repeat(2, 1, 1, 1)
    image = levels.expand(10, 3, 34, 34).contiguous()
    torch.testing.assert_close(warp(image), image)
    torch.testing.assert_close(correction[:5], correction[5:])
    assert correction.shape == (10, 4, 17, 17)
    assert torch.equal(correction * available, correction)


def test_training_warp_moves_color_before_sampling_in_the_supplied_direction():
    from demosaic.bayer_geometry import rectified_phases
    from demosaic.cfa import color_indices, mosaic
    from unified_training_optics import training_lens

    size, batch = 56, 16
    g = torch.Generator().manual_seed(8343)
    warp, offsets, known = training_lens(batch, size, g, device="cpu")
    axis = torch.arange(size).float()
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    plane = 0.1 + 0.002 * xx + 0.003 * yy
    light = plane[None, None].expand(batch, 3, -1, -1)
    colors = color_indices("RGGB").expand(batch, -1)
    truth, observed = mosaic(light, colors), mosaic(warp(light), colors)
    rectified = rectified_phases(observed, colors, offsets)
    cut = (known[:, 0, 0, 0].bool(), slice(None), slice(5, -5), slice(5, -5))
    err = (rectified[cut] - truth[cut]).abs().mean()
    assert err < 0.2 * (observed[cut] - truth[cut]).abs().mean()


def test_flat_field_constraint_folds_into_input_weights():
    from train_unified_calibration import tie_phase_dc

    model = UnifiedGAT()
    torch.nn.init.normal_(model.condition.weight, std=0.03)
    tie_phase_dc(model)
    x = torch.randn(2, 27, 1, 1).expand(2, 27, 12, 12)
    flat = model.condition(x).reshape(2, 64, 4, 12, 12)[..., 1:-1, 1:-1]
    torch.testing.assert_close(flat, flat[:, :, :1].expand_as(flat), atol=1.5e-6, rtol=1e-5)
    impulse = torch.zeros(1, 27, 12, 12)
    impulse[:, :, 6, 6] = 1
    response = model.condition(impulse).reshape(1, 64, 4, 12, 12)
    assert (response - response[:, :, :1]).abs().max() > 0.01


def test_blind_bayer_registration_recovers_opposing_color_shifts_for_every_layout():
    from demosaic.bayer_geometry import measured_color_flow
    from demosaic.cfa import PATTERNS, color_indices, mosaic

    y, x = torch.meshgrid(torch.arange(96), torch.arange(112), indexing="ij")

    def surface(x, y):
        return 0.5 + 0.10 * (x * 0.28 + y * 0.14).sin() + 0.12 * (y * 0.30 - x * 0.12).cos()

    image = torch.stack((surface(x - 1, y), surface(x, y), surface(x, y + 1)))
    colors = torch.stack([color_indices(p) for p in PATTERNS])
    obs = mosaic(image.expand(4, -1, -1, -1), colors)
    flow = measured_color_flow(obs, colors, 0)
    mean = flow[..., 24:-24, 24:-24].mean((-1, -2))
    truth = mean.new_tensor([1, 0, 0, -1]).expand_as(mean)
    assert (truth - mean).abs().amax() < 0.45
    flat = torch.as_tensor([0.18, 0.40, 0.62]).reshape(1, 3, 1, 1).expand(4, 3, 40, 56)
    assert measured_color_flow(mosaic(flat, colors), colors, 0.01).abs().amax() < 1e-6


def test_independent_physical_repeats_share_latent_image_but_not_sensor_noise():
    from unified_repeat_training import repeat_loss, repeat_materials

    rng = torch.Generator().manual_seed(36109)
    scene = torch.randint(65536, (2, 96, 96, 3), generator=rng)
    b = repeat_materials(scene, 80, rng, (0.002, 0.000001))
    for k in ("colors", "wb", "truth_field", "sigma", "target"):
        torch.testing.assert_close(b[k][::2], b[k][1::2], rtol=0, atol=0)
    assert (b["raw"][::2] - b["raw"][1::2]).abs().mean() > 1e-4
    truth = signed_gat(b["target"], b["shot"], b["read"])
    baseline = repeat_loss(truth, b, materials=True)
    faulty = truth.clone()
    faulty[::2] += 0.015
    assert baseline < 1e-8 and repeat_loss(faulty, b, materials=True) > baseline + 0.01


def test_refined_prior_preserves_blind_and_embedded_on_uninformative_sensor(monkeypatch):
    from demosaic.lateral_ca import RadialCA
    from demosaic.unified_inference import observation_prior

    profile = RadialCA((0, 1), (0, 0.001), (0, -0.0006))
    monkeypatch.setattr("demosaic.optical_calibration.embedded_field", lambda *_: (profile, "test"))
    raw = torch.full((128, 128), 0.25)
    for camera, expected in ((False, None), (True, profile)):
        field, receipt = observation_prior(
            "camera.raw", raw, "BGGR", 1e-3, 1e-6, "refined", camera=camera, device="cpu"
        )
        assert field == expected
        assert receipt["residual_fit"]["counts"] == [0, 0]
        assert receipt["prior"] == ("embedded" if camera else "blind")


def test_batched_bayer_registration_matches_reference_with_lateral_shift():
    import numpy as np
    from scipy.ndimage import gaussian_filter, map_coordinates

    from demosaic.ca_edges import refine_profile
    from demosaic.formats import bayer_phases
    from demosaic.lateral_ca import RadialCA
    from demosaic.radial_registration import refine_radial

    rng = np.random.default_rng(7903)
    h, w = 240, 288
    image = 0.3 + gaussian_filter(rng.normal(size=(h, w)).astype("f"), 1.5)
    nominal = RadialCA((0, 1), (0, 0), (0, 0))
    true = RadialCA((0, 1), (0.006, 0.006), (-0.005, -0.005))
    yy, xx = np.indices((h, w))
    pattern = "GBRG"
    masks = np.array(bayer_phases(pattern)).reshape(2, 2)[yy % 2, xx % 2]
    raw = image.copy()
    for c in (0, 2):
        dx, dy = true.offset(xx, yy, (h, w), c, inverse=True)
        shifted = map_coordinates(image, (yy + dy, xx + dx), order=1, mode="nearest")
        raw[masks == c] = shifted[masks == c]
    a, ar = refine_profile(raw, pattern, nominal, 0.00002, 1e-8)
    b, br = refine_radial(raw, pattern, nominal, 0.00002, 1e-8, device="cpu")
    assert ar["counts"] == br["counts"] and min(ar["counts"]) > 100
    for c in ("red", "blue"):
        np.testing.assert_allclose(getattr(a, c), getattr(b, c), atol=1e-6)
        assert abs(getattr(b, c)[-1] - getattr(true, c)[-1]) < 0.002


def test_fitted_decoder_metadata_binds_convex_rows_and_the_training_parent():
    import json

    from demosaic.unified_inference import _fitted_stage_weights

    donors = {"first": "1" * 64, "second": "2" * 64}
    metadata = dict(
        architecture="CameraStemGAT",
        weights="EMA with fitted stage mixture",
        stage_fit_parent=donors["first"],
        stage_fit_sources=json.dumps(donors),
        stage_fit_coefficients=json.dumps([[0.25, 0.75]] * 9),
    )
    assert _fitted_stage_weights(metadata)
    assert not _fitted_stage_weights(dict(metadata, stage_fit_parent="3" * 64))
    for rows in ([[0.25, 0.75]] * 8, [[-0.2, 1.2]] * 9, [[0.1, 0.5]] * 9):
        assert not _fitted_stage_weights(dict(metadata, stage_fit_coefficients=json.dumps(rows)))
