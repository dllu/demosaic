import torch

from cfa_repeat_training import crossed_cfa_readouts, crossed_cfa_risk, crossed_optical_batch, phase_and_repeat_loss
from demosaic.cfa import mosaic


def test_cfa_readouts_keep_radiance_and_register_all_four_patterns():
    scene = torch.rand(2, 3, 32, 28, generator=torch.Generator().manual_seed(7))
    shot = torch.tensor([0., 0.002])
    read = torch.tensor([0., 3e-6])
    raw, colors = crossed_cfa_readouts(scene, shot, read, torch.Generator().manual_seed(9))
    assert len(colors[:8:2].unique(dim=0)) == 4
    assert torch.equal(colors[:8], colors[8:])
    assert torch.equal(raw[::2], mosaic(scene[:1].expand(8, -1, -1, -1), colors[::2]))
    assert not torch.equal(raw[1:8:2], raw[9::2])


def test_repeat_noise_and_pattern_bias_partition_single_view_mse():
    rng = torch.Generator().manual_seed(77)
    target = torch.rand(2, 3, 17, 21, generator=rng, dtype=torch.float64)
    prediction = torch.randn(16, *target.shape[1:], generator=rng, dtype=torch.float64)
    mse, common, phase, variance = crossed_cfa_risk(prediction, target)
    torch.testing.assert_close(mse, common + phase + variance)
    delta = torch.tensor([-1., -2., 1., 2.], dtype=target.dtype)[:, None, None, None, None]
    observations = (target + delta).repeat(2, 1, 1, 1, 1).flatten(0, 1)
    mse, common, phase, variance = crossed_cfa_risk(observations, target)
    torch.testing.assert_close(phase, mse)
    torch.testing.assert_close(variance + common, torch.zeros_like(mse))


def test_signed_cross_read_estimate_does_not_rectify_random_noise():
    target = torch.zeros(1, 3, 16, 16)
    direction = torch.tensor([-1., 1., -1., 1.]).view(4, 1, 1, 1).expand(4, 3, 16, 16)
    mse, shared, between, repeat = crossed_cfa_risk(torch.cat((direction, -direction)), target)
    assert (between.item(), shared.item(), repeat.item(), mse.item()) == (-1., 0., 2., 1.)


def test_optical_batch_preserves_target_and_gradient_for_each_single_view():
    photo = torch.randint(65536, (2, 80, 96, 3), generator=torch.Generator().manual_seed(23))
    for pupil in (None, "circular"):
        batch = crossed_optical_batch(photo, 32, torch.Generator().manual_seed(71),
                                      0.0007, 0.000003, pupil=pupil)
        y = batch["target"]
        assert y.shape == (16, 3, 32, 32)
        assert torch.equal(y, y[:2].repeat(8, 1, 1, 1))
        assert torch.equal(batch["truth_field"], batch["truth_field"][:2].repeat(8, 1, 1, 1))
        assert (batch["sigma"].count_nonzero().item() == 0) == (pupil is None)
        assert phase_and_repeat_loss(y, batch).item() == 0
        perturbed = (y + 0.002).requires_grad_()
        loss = phase_and_repeat_loss(perturbed, batch)
        loss.backward()
        assert loss.isfinite() and torch.isfinite(perturbed.grad).all()
        assert (perturbed.grad.abs().flatten(1).sum(1) > 0).all()
