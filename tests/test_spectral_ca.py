import numpy as np
import torch

from demosaic.ca_optics import observe
from demosaic.cfa import color_indices
from demosaic.lateral_ca import RadialCA
from demosaic.spectral_ca import SpectralMeasurements, rectified_phases, tile_offsets


def test_phase_lookup_uses_absolute_radial_coordinate_and_bayer_phase():
    p = RadialCA((0.0, 0.55, 1.0), (-0.002, 0.0013, 0.001), (0.0013, -0.0005, -0.002))
    shape = (413, 621)
    positions = [(28, 14), (78, 290)]
    im = torch.randn(2, 4, 16, 23)
    maps = tile_offsets(im, positions, shape, p)
    for i, (y, x) in enumerate(positions):
        yy, xx = np.mgrid[y : y + 32, x : x + 46]
        expect = np.stack([d for c in (0, 2) for d in p.offset(xx, yy, shape, c)])
        np.testing.assert_allclose(maps[i], expect, atol=2e-6)
    colors = torch.stack([color_indices("BGGR"), color_indices("GRBG")])
    exact = rectified_phases(im, colors, maps * 0)
    torch.testing.assert_close(exact, im, rtol=0, atol=1e-5)
    modified = rectified_phases(im, colors, maps)
    torch.testing.assert_close(modified[colors == 1], im[colors == 1], atol=0, rtol=0)


def test_constant_scene_and_withheld_channel_verification():
    mod = SpectralMeasurements()
    n = 128
    y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    colors = color_indices("RGGB")[None]
    matched = torch.stack(
        [
            0.006
            + 0.001 * torch.cos(2 * torch.pi * (0.11 * (2 * x + i % 2) + 0.083 * (2 * y + i // 2)))
            for i in range(4)
        ]
    )[None]
    shot = torch.tensor([0.0012]).reshape(1, 1, 1, 1)
    read = torch.tensor([0.000003]).reshape(1, 1, 1, 1)
    plain, sharp = mod.separate(matched * 0 + 0.006, colors, shot, read)
    assert plain.abs().max() < 1e-7 and sharp.abs().max() < 1e-7
    m, _ = mod.separate(matched, colors, shot, read)
    heldout = matched.clone()
    heldout[:, [0, 2, 3]] = 0.006
    unsupported, _ = mod.separate(heldout, colors, shot, read)
    assert unsupported[:, :, 32:-32, 32:-32].std() < 0.15 * m[:, :, 32:-32, 32:-32].std()


def test_reducing_target_sigma_leaves_sensor_observation_identical():
    im = torch.randint(0, 60000, (2, 180, 180, 3), dtype=torch.int32)

    def draw(sigma):
        md = {}
        data = observe(
            im, torch.Generator().manual_seed(1337), metadata=md, target_sigma_subtract=sigma
        )
        return data, md

    a, ma = draw(0)
    b, mb = draw(0.45)
    for left, right in zip(a[:-1], b[:-1]):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert (mb["target_sigma"] == 0).all() and ma["target_sigma"].max() > 0
    assert b[-1].diff(dim=-1).abs().mean() > a[-1].diff(dim=-1).abs().mean()


def test_signed_cab_contrast_rejects_phase_reversal_and_respects_exposure():
    import sys
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from unittest.mock import patch

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = spec_from_file_location("cab_measurements", scripts / "score_cab_contrast.py")
    module = module_from_spec(spec)
    with patch.object(sys, "path", [str(scripts), *sys.path]):
        spec.loader.exec_module(module)
    y, x = np.mgrid[:160, :160]
    frequencies = [(0.12, 0.073), (-0.090, 0.071)]
    signal = sum(np.cos(2 * np.pi * (fx * x + fy * y)) for fx, fy in frequencies)

    def bands(image):
        return [module.spectra(image, f) for f in frequencies]

    reference = bands(1.0 + 0.12 * signal)
    noisy = bands(0.65 * (1.0 + 0.12 * signal))
    for contrast in (-0.5, 0.5, 1.0):
        _, measured = module.measure(
            reference, noisy, bands(0.65 * (1.0 + 0.12 * contrast * signal))
        )
        np.testing.assert_allclose(
            [m["coherent_relative_contrast"] for m in measured], contrast, atol=1.0e-4
        )
        np.testing.assert_allclose(
            [m["absolute_linear_amplitude_ratio"] for m in measured], 0.65 * contrast, atol=1.0e-4
        )


def test_clean_sensor_projection_respects_supplied_displacement_and_noise():
    from demosaic.cfa import mosaic
    from demosaic.spectral_ca import SpectralCA

    class Backbone(torch.nn.Module):
        config = None

        def set_noise(self, shot, read):
            pass

        def forward(self, packed, variance, colors, wb, matrix):
            return packed.new_full((len(packed), 3, 16, 16), 0.1)

    class Measurements(torch.nn.Module):
        harmonics = False

        def split_aligned(self, packed, aligned, colors, offsets, shot, read):
            return aligned, packed.new_zeros((len(packed), 3, 16, 16))

    model = SpectralCA(Backbone(), Measurements())
    model.project_adc = True
    model.set_noise(torch.tensor([0.0, 0.0, 0.001]), 0.0)
    colors = color_indices("GBRG")[None].expand(3, -1)
    packed = torch.rand(3, 4, 8, 8) * 0.6 + 0.1
    field = torch.zeros(3, 4, 16, 16)
    field[1, 0].fill_(0.5)
    predicted = model(packed, torch.zeros_like(packed), colors, lens_offsets=field)
    torch.testing.assert_close(mosaic(predicted[:1], colors[:1]), packed[:1], atol=1.0e-6, rtol=0)
    torch.testing.assert_close(predicted[1:], torch.full_like(predicted[1:], 0.1))


def test_release_dispatch_binds_the_optical_weights_and_quality_parent():
    import hashlib

    from safetensors import safe_open

    from demosaic.release_models import MODES, SPECTRAL_CA_SHA256, checkpoint_path
    from demosaic.restore import parser

    args = parser().parse_args(["infer", "scene.raf", "output.tif", "--mode", "spectral-ca"])
    weight = checkpoint_path(args.mode)
    with weight.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SPECTRAL_CA_SHA256
    with safe_open(weight, framework="pt") as tensors:
        assert tensors.metadata()["parent"] == MODES["quality"].sha256
        assert tensors.metadata()["weights"] == "EMA"
        keys = tensors.keys()
        assert any(key.startswith("decoder.4.") for key in keys)


def test_optical_supervision_preserves_highlight_radiance_and_native_sampling():
    canvas = torch.full((2, 108, 108, 3), 50000, dtype=torch.int32)
    canvas[:, ::2] = 12000
    meta = {}

    def draw(headroom):
        return observe(
            canvas,
            torch.Generator().manual_seed(99411),
            size=64,
            metadata=meta,
            ideal_lens=True,
            native_sampling=True,
            exposure_stops=(2, 2),
            target_headroom=headroom,
            noise_profile=(0, 0),
        )

    bound = draw(False)
    physical = draw(True)
    for a, b in zip(bound[:-1], physical[:-1]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert physical[-1].max() > 2 and bound[0].max() <= 1.00001
    torch.testing.assert_close(bound[-1], physical[-1].clamp(0, 1))
    # Source pixels repeat on the 2x integration grid. Its aligned quadrature
    # must recover a native row without blending it with the neighboring row.
    wb = physical[3][:, :, None, None]
    for index, (sx, sy) in enumerate(meta["subpixel_origin_xy"][:, :, 0, 0] // 2):
        levels = canvas[index, sy : sy + 64, sx : sx + 64, 1].float() / 65535 * 4
        torch.testing.assert_close((physical[-1] * wb)[index, 1], levels, atol=2e-5, rtol=1e-5)


def test_measured_color_fit_counts_the_corner_once_and_preserves_saturation():
    from demosaic.spectral_ca import reconcile_measured_color, reconcile_radiance

    colors = torch.tensor([[0, 1, 1, 2]])
    prediction = torch.full((1, 3, 96, 96), 0.2)
    packed = torch.full((1, 4, 48, 48), 0.2)
    packed[:, :, 0, 0] += 0.03
    shot, read = torch.tensor(0.0), torch.tensor(1.0e-4)
    old = reconcile_radiance(prediction, packed, packed, colors, shot, read)
    fitted = reconcile_measured_color(prediction, packed, packed, colors, shot, read)
    assert (old - prediction).abs().max() > 1e-3
    assert (fitted - prediction).abs().max() < 1e-6

    # Near the ADC ceiling, a noisy low observation is a biased sample of the
    # true radiance. The fit should leave the reconstructed highlight intact.
    bright = torch.full_like(prediction, 1.05)
    low_measurement = torch.full_like(packed, 0.95)
    torch.testing.assert_close(
        reconcile_measured_color(bright, low_measurement, low_measurement, colors, shot, read),
        bright,
        rtol=0,
        atol=0,
    )


def test_frequency_transfer_penalizes_reversed_phase_and_unrelated_noise():
    import score_ca_transfer

    rng = np.random.default_rng(46513)
    signal = rng.normal(size=(96, 96))
    noise = rng.normal(size=signal.shape)
    cases = {"half": 0.5 * signal + 0.04, "reversed": -signal, "noisy": signal + noise}
    results = score_ca_transfer.frequency_bands(signal, cases)
    for band in results:
        row = band["methods"]
        np.testing.assert_allclose(row["half"]["signed_transfer"], 0.5)
        np.testing.assert_allclose(row["half"]["relative_error_rms"], 0.5)
        np.testing.assert_allclose(row["reversed"]["signed_transfer"], -1)
        np.testing.assert_allclose(row["reversed"]["relative_error_rms"], 2)
        assert row["noisy"]["relative_error_rms"] > 0.7
    assert all(not band["methods"] for band in score_ca_transfer.frequency_bands(signal * 0, cases))


def test_two_views_transpose_rectified_bayer_samples_and_variance_together():
    from demosaic.cfa import unpack
    from demosaic.spectral_ca import SpectralCA

    class Backbone(torch.nn.Module):
        config = None

        def set_noise(self, shot, read):
            pass

        def forward(self, packed, variance, colors, wb, matrix):
            self.seen.append((packed, variance, colors))
            return unpack(packed + variance).expand(-1, 3, -1, -1)

    class Measurements(torch.nn.Module):
        harmonics = False

        def split_aligned(self, packed, aligned, colors, offsets, shot, read):
            return aligned, 0

    trunk = Backbone()
    trunk.seen = []
    model = SpectralCA(trunk, Measurements())
    model.paired_views = True
    model.set_noise(0.001, 1e-6)
    raw = torch.rand(2, 4, 12, 19)
    variance = 0.001 * raw + 1e-6
    colors = torch.stack([color_indices("RGGB"), color_indices("GBRG")])
    field = torch.full((2, 4, 24, 38), 0.65)
    aligned = rectified_phases(raw, colors, field)
    result = model(raw, variance, colors, lens_offsets=field)
    torch.testing.assert_close(result, unpack(aligned + variance).expand(-1, 3, -1, -1))
    first, other = trunk.seen
    for a, b in zip(first[:2], other[:2]):
        torch.testing.assert_close(unpack(a).transpose(-1, -2), unpack(b))
    torch.testing.assert_close(other[2].view(-1, 2, 2), first[2].view(-1, 2, 2).transpose(-1, -2))


def test_zero_readout_and_finite_support_on_a_blank_non_square_detector():
    from demosaic.spectral_support import (
        LocalSpectralSupport,
        SensorReadout,
        SpatialSpectralSupport,
    )

    torch.manual_seed(781)
    raw = torch.full((2, 4, 16, 25), 0.05)
    colors = torch.stack([color_indices("GRBG"), color_indices("BGGR")])
    variance = torch.full_like(raw, 1e-5)
    for gate in (LocalSpectralSupport(), SpatialSpectralSupport()):
        value = gate(torch.zeros_like(raw), raw - 0.05, variance, colors)
        assert value.shape == (2, 1, 16, 25)
        assert torch.isfinite(value).all() and (value >= 0).all() and (value <= 1).all()
    rgb = torch.rand(2, 3, 32, 50)
    prediction = SensorReadout()(rgb, raw, colors, None, 0.001, 1e-6, None)
    torch.testing.assert_close(prediction, rgb, atol=0, rtol=0)


def test_boundary_control_and_repeat_noise_decomposition(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_spectral_leakage import observation, scores
    from evaluate_spectral_repeat_snr import powers

    obs = observation(20411, coupled=True, junction=True)
    control, active, base, field, _, distance, *_ = obs
    assert np.array_equal(active[distance >= 6], control[distance >= 6])
    perfect = scores([base, base + field], obs)
    for key, metrics in perfect.items():
        if key.startswith("outside"):
            assert metrics["signed_transfer"] == metrics["exterior_highpass_dn16"] == 0
    truth = torch.full((1, 3, 3, 5), 2.0)
    values = torch.cat([truth - 0.5, truth + 0.5])
    result = powers(values, truth)
    assert result["signal"] == 4 and result["error"] == 0.25
    assert result["repeat_variance"] == 0.5
    assert result["bias_squared_estimate"] == -0.25


def test_crossing_intervention_reuses_photons_and_read_noise_outside_changed_wire(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from spectral_interventions import intervention

    from demosaic.cfa import unpack
    from demosaic.spectral_support import CalibratedDetailReadout

    scenes = torch.full((4, 144, 144, 3), 18391, dtype=torch.int32)
    raw, colors, _, _, truth, support = intervention(
        scenes, 96, torch.Generator().manual_seed(613928), (0.0012, 3.2e-6)
    )
    unchanged = torch.nn.functional.max_pool2d(support, 17, 1, 8) == 0
    assert unchanged.sum() > 100
    left, right = unpack(raw).chunk(2)
    torch.testing.assert_close(left[unchanged], right[unchanged], rtol=0, atol=0)
    torch.testing.assert_close(
        CalibratedDetailReadout()(truth, truth, raw, colors, None, 0.0012, 3.2e-6),
        truth,
        rtol=0,
        atol=0,
    )


def test_monochromatic_controls_and_featureless_surface_measurements(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_spectral_color import chromatic_observation
    from audit_spectral_nulls import residual_metrics

    for channel in range(3):
        raw, colors, _, _, pattern = chromatic_observation(75100 + channel, channel, size=64)
        active = np.tile(colors.numpy().reshape(2, 2), (32, 32)) == channel
        np.testing.assert_array_equal(raw[0, ~active], raw[1, ~active])
        assert np.any(raw[0, active] != raw[1, active])
        assert pattern.std() > 0
    truth = np.full((3, 96, 96), 0.02, dtype=np.float32)
    assert all(value == 0 for value in residual_metrics(truth, truth).values())
    wave = np.sin(np.arange(96) * 2 * np.pi / 8) * 0.002
    colored = truth.copy()
    colored[1] += wave
    measured = residual_metrics(colored, truth)
    assert measured["largest_green_sinusoid_dn16"] > 100
    assert measured["chroma_highpass_rms_dn16"] > 50


def test_chromatic_support_regresses_measured_colors_in_bayer_order():
    from demosaic.spectral_support import ChromaticSpectralSupport

    support = ChromaticSpectralSupport()
    observed = torch.randn(2, 4, 18, 25)
    template = torch.randn_like(observed)
    variance = torch.ones_like(observed)
    colors = torch.stack([color_indices("RGGB"), color_indices("GBRG")])
    features = []
    with support.net[0].register_forward_pre_hook(lambda _, inputs: features.append(inputs[0])):
        prediction = support(template, observed, variance, colors)
        permute = [3, 1, 2, 0]
        support(template[:, permute], observed[:, permute], variance, colors[:, permute])
    torch.testing.assert_close(features[0][0], features[1][0], atol=0, rtol=0)
    torch.testing.assert_close(prediction, torch.full((2, 3, 18, 25), 0.7))
    assert features[0].shape == (2, 72, 18, 25)


def test_spectral_candidate_cli_requires_the_matching_mode(tmp_path):
    import pytest

    from demosaic.restore import parser, restore

    args = parser().parse_args(
        [
            "infer",
            "input.raf",
            "out.tiff",
            "--mode",
            "quality",
            "--spectral-checkpoint",
            str(tmp_path / "endpoint.safetensors"),
        ]
    )
    with pytest.raises(ValueError, match="require --mode spectral-ca"):
        restore(args)


def test_optical_readout_uses_each_pixels_displacement_and_skips_absent_geometry():
    from demosaic.spectral_ca import SpectralCA

    class Backbone(torch.nn.Module):
        config = None

        def set_noise(self, shot, read):
            pass

        def forward(self, raw, variance, colors, wb, matrix):
            return raw.new_zeros(len(raw), 3, 16, 16)

    class Measurements(torch.nn.Module):
        harmonics = False

        def split_aligned(self, raw, aligned, colors, offsets, shot, read):
            return aligned, raw.new_zeros(len(raw), 3, 16, 16)

    class Optical(torch.nn.Module):
        def forward(self, raw, offsets, colors, wb, shot, read):
            return raw.new_ones(len(raw), 3, 16, 16)

    class Readout(torch.nn.Module):
        def forward(self, prediction, optical, *args):
            return optical

    model = SpectralCA(Backbone(), Measurements())
    model.calibrated_detail_only = True
    model.set_noise(0.0012, 3.2e-6)
    model.detail_readout = Readout()
    raw = torch.zeros(1, 4, 8, 8)
    c = color_indices("RGGB")[None]
    assert torch.count_nonzero(model(raw, raw, c)) == 0
    model.direct_inverse = Optical()
    field = torch.zeros(1, 4, 16, 16)
    field[:, 0, :, :8] = 0.25
    result = model(raw, raw, c, lens_offsets=field)
    torch.testing.assert_close(result[..., :8], torch.full_like(result[..., :8], 0.25))
    assert torch.count_nonzero(result[..., 8:]) == 0


def test_boundary_support_conditions_on_which_side_of_an_edge_contains_photons():
    from demosaic.spectral_support import BoundarySpectralSupport

    class UnitGain(torch.nn.Module):
        def forward(self, template, *args):
            return torch.ones_like(template[:, :1])

    gate = BoundarySpectralSupport()
    gate.learned = UnitGain()
    template = torch.ones(1, 4, 47, 74)
    variance = torch.full_like(template, 0.03)
    colors = torch.tensor([[2, 1, 1, 0]])
    blank = gate(template * 0, template * 0, variance, colors)
    torch.testing.assert_close(blank[:, 1], torch.ones_like(blank[:, 1]))
    torch.testing.assert_close(blank[:, 0], torch.full_like(blank[:, 0], 0.78))
    torch.testing.assert_close(blank[:, 2], blank[:, 0])

    measured = template.clone()
    measured[..., 35:] = 0
    response = gate(template, measured, variance, colors)
    assert response.shape == (1, 3, 47, 74)
    assert (response[0, :, 23, 27] > 1.3).all()
    assert (response[0, :, 23, 43] < 0.65).all()
    order = [3, 2, 1, 0]
    torch.testing.assert_close(
        response, gate(template[:, order], measured[:, order], variance[:, order], colors[:, order])
    )
