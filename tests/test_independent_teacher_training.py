import torch
from independent_teacher_training import independent_observation
from unified_frame_training import calibrate_adc

from demosaic.cfa import color_indices, mosaic


def exposure():
    colors = color_indices("RGGB")[None].repeat(2, 1)
    target = torch.tensor([0.02, 0.08, 0.12]).view(1, 3, 1, 1).expand(2, 3, 160, 160)
    raw = mosaic(target, colors)
    return dict(raw=raw, target=target, colors=colors, shot=torch.full((2,), 0.0004),
                read=torch.full((2,), 4e-6), domain="photo", mask=None)


def test_redraw_preserves_calibration_and_samples_independent_photons():
    batch = exposure()
    gen = torch.Generator().manual_seed(1458)
    span = calibrate_adc(batch, gen)
    original = batch["raw"].clone()
    state = gen.get_state()
    a = independent_observation(batch, span, gen)
    b = independent_observation(batch, span, torch.Generator().manual_seed(8271))
    torch.testing.assert_close(gen.get_state(), state)
    torch.testing.assert_close(batch["raw"], original)
    torch.testing.assert_close(a["saturation_cutoff"], batch["saturation_cutoff"])
    codes = a["raw"] * span
    torch.testing.assert_close(codes, codes.round(), atol=0.001, rtol=0)
    truth = mosaic(batch["target"], batch["colors"])
    unit = (truth * 0.0004 + 4e-6).sqrt()
    e, f = [(q["raw"] - truth) / unit for q in (a, b)]
    assert abs((e * f).mean()) < 0.035
    assert abs(e.square().mean() - 1) < 0.04


def test_shared_optics_uses_sensor_expectation_and_one_adc_draw():
    batch = exposure()
    batch.update(domain="optical", optical_pair=True, shared_psf=True,
                 detector_expectation=torch.full_like(batch["raw"], 0.2))
    batch["detector_expectation"][:, 2] = 2.5
    gen = torch.Generator().manual_seed(71)
    span = calibrate_adc(batch, gen, states=2)
    new = independent_observation(batch, span, gen)
    torch.testing.assert_close(new["raw"][0], new["raw"][1], rtol=0, atol=0)
    assert abs(new["raw"][:, 0].mean() - 0.2) < 0.001
    assert (new["raw"][:, 2] >= new["saturation_cutoff"][:, 2]).all()


def test_registered_measurements_are_preserved_and_adc_only_is_deterministic():
    b = exposure()
    b.update(domain="paired", mask=torch.ones_like(b["target"], dtype=torch.bool))
    gen = torch.Generator().manual_seed(99)
    assert calibrate_adc(b, gen) is None
    assert independent_observation(b, None, gen) is b
    b = exposure()
    b["shot"].zero_()
    b["read"].zero_()
    span = calibrate_adc(b, gen)
    torch.testing.assert_close(independent_observation(b, span, gen)["raw"], b["raw"])
