import types

import pytest
import torch

from demosaic.cfa import color_indices, pack
from demosaic.frame_geometry import coordinates, fit_radial, radial_field, sensor_frame
from demosaic.unified_frame import FrameUnifiedGAT, WindowAttention
from demosaic.unified_gat import signed_gat
from demosaic.unified_inference import detector_cutoffs


def test_one_sided_read_likelihood_uses_only_same_phase_and_preserves_exact_codes():
    from scipy.special import ndtr, ndtri

    from sensor_tail_training import fit_read_likelihood

    expected_scale, expected_prior = 3.0, 0.00075
    tail = ndtr(-5 / expected_scale)
    median = -expected_scale * ndtri(0.5 * tail)
    fitted = fit_read_likelihood(
        {"negative": {"probability": expected_prior * tail, "quantiles": [5, median, 9]}}
    )
    assert fitted.scale == pytest.approx(expected_scale)
    assert fitted.prior == pytest.approx(expected_prior)
    phase = torch.tensor([0.01, 0.03, 0.07, 0.14])
    packed = phase[None, :, None, None].expand(2, 4, 7, 9).clone()
    packed[..., 3, 4] = -0.016
    packed[..., 2, 4] = 1.0
    packed[..., 4, 4] = -0.02
    out = fitted.marginalize(packed, torch.tensor([4e-6, 0.0]))
    torch.testing.assert_close(out[0, :, 3, 4], phase, rtol=1e-6, atol=1e-8)
    assert torch.equal(out[1], packed[1])
    high_precision = packed.double() + 1e-12
    assert torch.equal(fitted.marginalize(high_precision, 0), high_precision)
    assert torch.equal(out[packed >= 0], packed[packed >= 0])
    single = packed[..., 3:4, 4:5]
    assert torch.equal(fitted.marginalize(single, 4e-6), single)


def test_read_likelihood_keeps_clipping_bits_when_replacing_a_deep_negative():
    from demosaic.read_likelihood import ReadLikelihood

    model = FrameUnifiedGAT().eval()
    model.set_noise(0.001, 4e-6)
    model.read_likelihood = ReadLikelihood(0.00075, 3.0)
    # Four saturated neighbors can yield a saturated replacement value but the
    # sensor never clipped the replaced sample.
    packed = torch.ones(1, 4, 12, 14)
    packed[0, 0, 5, 5] = -0.02
    capture = []
    model.stem.register_forward_pre_hook(lambda _, args: capture.append(args[0]))
    with torch.no_grad():
        model(packed, None, color_indices("RGGB"))
    bits = capture[0][:, 9:12].sum(1)
    assert bits.sum() == packed.numel() - 1
    assert bits[0, 10, 10] == 0


def test_global_radial_fit_recovers_axes_and_agrees_in_overlapping_tiles():
    torch.manual_seed(8217)
    origins = torch.cartesian_prod(torch.arange(50, 1150, 150), torch.arange(40, 900, 140))
    frames = sensor_frame(origins, (1000, 1300), device="cpu")
    xy = coordinates(frames, 48, 48)
    coeff = torch.tensor([[[2.8, 1.0, 0.05, -0.12], [-3.0, 0.63, -0.14, 0.08]]])
    truth = radial_field(coeff, xy)
    sample = truth + 0.12 * torch.randn_like(truth)
    sample[::7] += 1.5
    evidence = torch.ones(len(origins), 1, 24, 24)
    evidence[::7] *= 0.05
    fitted = fit_radial(sample, xy, evidence, whole_frame=True)
    assert (radial_field(fitted, xy) - truth).abs().mean() < 0.06
    one, two = sensor_frame([[220, 65], [238, 73]], (1000, 1300), device="cpu")
    a, b = [radial_field(fitted, coordinates(f[None], 32, 40)) for f in (one, two)]
    torch.testing.assert_close(a[..., 8:, 18:], b[..., :24, :22], atol=3e-7, rtol=1e-6)
    assert not fit_radial(sample, xy, evidence * 0, whole_frame=True).any()


def test_shared_spatial_stem_tracks_cfa_color_and_measured_clipping():
    model = FrameUnifiedGAT().eval()
    meta = types.SimpleNamespace(
        black_levels=[64, 128, 100, 75], white_levels=[4030, 4200, 4090, 4095], adc_white_level=4095
    )
    cutoffs = detector_cutoffs(meta)
    assert cutoffs[1] == pytest.approx((4095 - 128 - 0.5) / (4200 - 128))
    assert max(cutoffs) < 1
    model.set_noise(1e-4, 2e-6)
    torch.manual_seed(19173)
    raw = torch.rand(1, 1, 32, 40) * 1.05
    feature, conditioning = [], []
    h1 = model.stem.register_forward_pre_hook(lambda _, args: feature.append(args[0].detach()))
    h2 = model.metadata.register_forward_pre_hook(
        lambda _, args: conditioning.append(args[0].detach())
    )
    model.backbone.m_tail.weight.data.zero_()
    for layout in ["RGGB", "BGGR", "GRBG", "GBRG"]:
        c = color_indices(layout)
        p = pack(raw)
        wb = torch.tensor([[2.3, 1.0, 1.5]])
        matrix = torch.eye(3)[None] + 0.03
        with torch.no_grad():
            z, aux = model(
                p,
                None,
                c,
                wb,
                matrix,
                lens_offsets=p.new_zeros(1, 4, 32, 40),
                blur_sigma=(0, 0, 0),
                saturation_cutoff=cutoffs,
                return_aux=True,
                return_gat=True,
            )
        torch.testing.assert_close(z, aux["anchor"], rtol=0, atol=0)
        sparse = feature[-1]
        torch.testing.assert_close(
            sparse[:, :3].sum(1), signed_gat(raw, 1e-4, 2e-6)[:, 0] / aux["span"][:, 0]
        )
        masks = sparse[:, 6:9]
        assert torch.all(masks.sum(1) == 1)
        for phase in range(4):
            grid = (..., slice(phase // 2, None, 2), slice(phase % 2, None, 2))
            assert masks[:, c[phase]][grid].all()
            assert torch.equal(
                sparse[:, 9 + c[phase]][grid].bool(), (p[:, phase] >= cutoffs[phase])
            )
        torch.testing.assert_close(conditioning[-1][:, :3], wb.log2())
        torch.testing.assert_close(conditioning[-1][:, 3:12], (matrix - torch.eye(3)).flatten(1))
    h1.remove()
    h2.remove()


def test_noise_anchored_coordinates_ignore_a_distant_highlight():
    model = FrameUnifiedGAT().eval()
    model.set_noise(0.0006, 0.000005)
    raw = torch.ones(1, 4, 16, 16) * 0.015
    colored = raw.clone()
    colored[..., -2:, -2:] = 1.2
    with torch.no_grad():
        aux = [
            model(
                t,
                None,
                color_indices("RGGB"),
                lens_offsets=t.new_zeros(1, 4, 32, 32),
                return_aux=True,
            )[1]
            for t in (raw, colored)
        ]
    torch.testing.assert_close(aux[0]["span"], aux[1]["span"], atol=0, rtol=0)
    torch.testing.assert_close(aux[0]["anchor"][..., :12, :12], aux[1]["anchor"][..., :12, :12])


def test_attention_in_the_bottleneck_preserves_flat_features_and_handles_partial_windows():
    block = WindowAttention(16, 16, 4)
    x = torch.rand(2, 16, 13, 19)
    torch.testing.assert_close(block(x), x, rtol=0, atol=0)
    torch.nn.init.normal_(block.project.weight, std=0.1)
    flat = x[..., :1, :1].expand_as(x)
    torch.testing.assert_close(block(flat), flat, rtol=1e-6, atol=1e-6)
    result = block(x)
    assert result.shape == x.shape and not torch.equal(result, x)
    result.square().mean().backward()
    assert torch.isfinite(block.qkv.weight.grad).all() and block.qkv.weight.grad.abs().sum() > 0


def test_training_epoch_covers_all_sources_across_partial_shards_and_resume(tmp_path):
    import hashlib
    import json

    import numpy as np
    from unified_frame_training import SourceEpoch

    shards = []
    for i, values in enumerate(([0, 1, 2, 3], [4, 5, 6, 7], [8, 9])):
        f = tmp_path / f"{i}.npy"
        np.save(f, np.array(values, dtype=np.int32))
        shards.append(
            dict(file=f.name, count=len(values), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        )
    (tmp_path / "bank.json").write_text(
        json.dumps(dict(shards=shards, photo_sources=8, procedural_sources=2))
    )
    pool = SourceEpoch(tmp_path)
    first = pool.batch(0, 10, device="cpu")
    assert first.sort().values.tolist() == list(range(10))
    overlap = pool.batch(7, 8, device="cpu")
    torch.testing.assert_close(first[-3:], overlap[:3])
    torch.testing.assert_close(SourceEpoch(tmp_path).batch(10, 5, device="cpu"), overlap[3:])


def test_public_tiler_fits_one_lens_for_a_full_export_and_native_roi():
    from demosaic.inference import restore_tiled

    torch.manual_seed(39162)
    raw = torch.rand(64, 80) * 0.4
    model = FrameUnifiedGAT().eval()
    options = dict(
        shot=0.0002, read=0.000001, tile=32, overlap=8, batch_size=2, device="cpu", amp=False
    )
    full, entire = restore_tiled(model, raw, color_indices("RGGB"), **options)
    box = (18, 13, 29, 24)
    crop, local = restore_tiled(model, raw, color_indices("RGGB"), roi=box, **options)
    torch.testing.assert_close(crop, full[:, 13:37, 18:47], rtol=0, atol=2e-7)
    assert entire["blind_radial_coefficients"] == local["blind_radial_coefficients"]


def test_encoder_optics_preserves_dc_and_ideal_lens():
    import torch
    from torch.nn import functional as F
    from demosaic.optical_conditioning import OpticalConditioning, optical_coordinates

    flow = torch.zeros(2, 4, 48, 40)
    flow[1, 0] = torch.linspace(-3, 3, 40)
    sigma = torch.tensor([[0, 0, 0], [0.5, 1.0, 0.7]])[:, :, None, None]
    coordinates = F.avg_pool2d(optical_coordinates(flow, sigma), 2)
    model = OpticalConditioning()
    features = torch.randn(2, 128, 24, 20)
    gain = model.half_scale(coordinates)
    result = model.modulate(features, gain)
    torch.testing.assert_close(result, features, rtol=0, atol=0)
    (result * torch.randn_like(result)).sum().backward()
    assert model.half_scale.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.half_scale.weight.fill_(0.15)
    gain = model.half_scale(coordinates)
    modeled = model.modulate(features, gain)
    torch.testing.assert_close(modeled[0], features[0], rtol=0, atol=0)
    assert (modeled[1] - features[1]).abs().mean() > 0.01
    dc = torch.full_like(features, 0.25)
    torch.testing.assert_close(model.modulate(dc, gain), dc, rtol=0, atol=0)
