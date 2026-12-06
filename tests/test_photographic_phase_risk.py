import pytest
import torch

from photographic_phase_risk import photographed_phase_risk


def test_two_directions_keep_their_sign_position_and_amplitude():
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    texture = (torch.cos(x * torch.pi / 4) + torch.cos(y * torch.pi / 3)) / 30
    visible = (x < 33).float()
    target = torch.stack((texture * 0, texture, texture * 0, texture * visible))[:, None]
    pairs = target.repeat(2, 1, 1, 1, 1)
    noise = torch.full_like(target, 1e-5)
    assert photographed_phase_risk(pairs, target, noise) == 0
    assert photographed_phase_risk(pairs.roll(2, -1), target, noise) > 0.1
    assert photographed_phase_risk(-pairs, target, noise) > 1
    assert photographed_phase_risk(pairs * 0.4, target, noise) > 0.1
    delta = torch.randn_like(pairs[0]) * 0.001
    assert photographed_phase_risk(pairs + torch.stack((delta, -delta)), target, noise) < 1e-11


def test_flat_fields_have_no_phase_target_and_finite_derivative():
    target = torch.zeros(4, 3, 48, 48)
    estimate = torch.randn(2, *target.shape, requires_grad=True)
    loss = photographed_phase_risk(estimate, target, torch.zeros_like(target))
    loss.backward()
    assert loss == 0 and torch.equal(estimate.grad, torch.zeros_like(estimate))
    with pytest.raises(ValueError):
        photographed_phase_risk(estimate[:1], target, target)


def test_independent_transfer_decomposition_preserves_the_signed_noise_estimate():
    from photographic_phase_risk import independent_texture_risk

    y, x = torch.meshgrid(torch.arange(128), torch.arange(128), indexing="ij")
    texture = (torch.cos(x * torch.pi / 5) + 0.25 * torch.cos(y * torch.pi / 4)) / 100
    target = torch.stack((0 * texture, texture, 0 * texture, texture * (y < 70)))[:, None]
    variance = torch.full_like(target, 1e-5)
    a, b = 1.5 * target, 0.5 * target
    bias, repeat = independent_texture_risk(torch.stack((a, b)), target, variance, 64)
    assert float(bias) == pytest.approx(-0.25, abs=1e-5)
    assert float(repeat) == pytest.approx(0.5, abs=1e-5)
    for width in (32, 64, 96):
        shrink, stochastic = independent_texture_risk(
            torch.stack((b, b)), target, variance, width
        )
        assert float(shrink) == pytest.approx(0.25, abs=1e-5)
        assert stochastic == 0
    flat = torch.zeros_like(target)
    estimates = torch.randn(2, *target.shape, requires_grad=True)
    zero = sum(independent_texture_risk(estimates, flat, variance, 64))
    zero.backward()
    assert zero == 0 and estimates.grad.count_nonzero() == 0
