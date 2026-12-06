import torch
from demosaic.unified_gat import signed_gat
from physical_radiance_training import camera_mean_loss, radiance_deviance


def test_signed_deviance_gradient_and_gaussian_limit():
    t = torch.tensor([-0.03, 0.0, 1e-5, 0.1, 0.5, 2.0], dtype=torch.float64)
    for a in (0.0, 1e-12, 0.0003, 0.008):
        p = t[:, None].expand(-1, len(t)).clone().requires_grad_()
        b = torch.full_like(p, 0.000015**2 + 0.375 * a * a)
        value = radiance_deviance(p, t[None, :], a, b)
        assert value.isfinite().all() and (value >= -1e-12).all()
        assert torch.equal(value.diag(), torch.zeros_like(t))
        (g,) = torch.autograd.grad(value.sum(), p)
        expected = (p - t[None, :]) / (b + a * p.clamp_min(0))
        torch.testing.assert_close(g, expected, rtol=2e-6, atol=1e-7)
        if a == 0:
            torch.testing.assert_close(value, 0.5 * (p - t[None, :]).square() / b)


def test_expected_score_selects_conditional_linear_mean():
    x = torch.tensor([0.01, 0.001, -0.001, 0.028], dtype=torch.float64)
    p = x.mean().detach().requires_grad_(True)
    v = radiance_deviance(p, x, 0.002, torch.tensor(1e-5, dtype=x.dtype)).mean()
    assert abs(torch.autograd.grad(v, p)[0]) < 1e-10


def test_unobserved_reference_and_adc_only_have_zero_gradient():
    a = torch.tensor([0.001, 0.0])
    b = torch.tensor([0.00001, 0.0])
    target = torch.full((2, 3, 36, 36), 0.12)
    raw = torch.full((2, 4, 18, 18), 0.12)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[:, 0] = False
    target[:, 0] = float("nan")
    z = signed_gat(torch.full_like(target, 0.2), a, b).requires_grad_()
    loss = camera_mean_loss(
        z, dict(raw=raw, shot=a, read=b, target=target, mask=mask, saturation_cutoff=1.0)
    )
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad[0, 1:].abs().sum() > 0
    assert z.grad[:, 0].abs().sum() == 0 and z.grad[1].abs().sum() == 0
