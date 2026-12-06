import pytest
import torch
from torch import nn

from decoder_hint_training import capture_features, spatial_decoder_loss


def test_cross_fitted_map_preserves_registered_detail_and_detaches_teacher():
    rng = torch.Generator().manual_seed(73)
    student = torch.randn(4, 5, 66, 72, generator=rng, requires_grad=True)
    teacher = torch.einsum("oc,bchw->bohw", torch.randn(9, 5, generator=rng), student.detach())
    teacher.requires_grad_()
    aligned = spatial_decoder_loss(student, teacher)
    shifted = spatial_decoder_loss(student.roll(4, -1), teacher)
    assert aligned < 0.02 < shifted
    aligned.backward()
    assert student.grad.abs().sum() > 0
    assert teacher.grad is None


def test_optical_difference_preserves_sign_in_common_basis():
    rng = torch.Generator().manual_seed(11)
    soft, detail = torch.randn(2, 4, 7, 50, 54, generator=rng)
    teacher = torch.cat([soft, soft + 0.4 * detail])
    same, missing, opposite = [
        spatial_decoder_loss(torch.cat([soft, soft + strength * detail]), teacher, shared_psf=True)
        for strength in (0.4, 0.0, -0.4)
    ]
    assert same < missing < opposite
    flat = torch.zeros_like(teacher, requires_grad=True)
    spatial_decoder_loss(flat, flat.detach(), shared_psf=True).backward()
    assert flat.grad.isfinite().all()


def test_capture_releases_hooks_on_exception():
    student, teacher = nn.Identity(), nn.Identity()
    x = torch.ones(1, requires_grad=True)
    with pytest.raises(ValueError, match="single registered"):
        with capture_features(student, teacher) as features:
            teacher(x)
            assert not features["teacher"].requires_grad
            student(x)
            student(x)
    assert not student._forward_hooks and not teacher._forward_hooks


def test_lamp_slot_uses_optical_labels_without_invoking_the_teacher():
    from decoder_hint_training import distilled_loss
    from naf_sensor_training import SCHEDULE

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = nn.ModuleList([nn.Identity()])

    net = Net()
    mentors = {"quality": Net(), "frame": Net()}
    loss = distilled_loss(lambda *a, **kw: 7, net, mentors)
    assert (
        loss(net, None, mentors, None, {"domain": "optical"}, SCHEDULE.index("lamp"), 100, None)
        == 7
    )
