import pytest
import torch
from projected_distillation import projected_teacher_loss


def batch(target, mask=None):
    return {
        "target": target,
        "shot": target.new_zeros(len(target)),
        "read": target.new_zeros(len(target)),
        "mask": mask,
    }


@pytest.mark.parametrize("shape", [(2, 3, 32, 32), (1, 3, 35, 41)])
def test_only_reference_supported_bands_pull_student(shape):
    student = torch.zeros(shape, requires_grad=True)
    texture = (torch.arange(shape[-1]) % 2 * 2 - 1).expand(shape).float()
    target = 0.03 * texture + 0.2
    # The teacher exaggerates contrast and has a color bias in the wrong direction.
    teacher = 0.09 * texture - 0.2
    projected_teacher_loss(student, teacher, batch(target)).backward()
    grad = student.grad[..., 8:-8, 8:-8]
    assert (grad * texture[..., 8:-8, 8:-8]).mean() < 0
    # At full blocks the spatially constant component is entirely rejected.
    torch.testing.assert_close(
        grad[..., :8, :8].mean((-1, -2)), grad[..., :1, :1].mean((-1, -2)) * 0, atol=1e-6, rtol=0
    )
    assert (grad * target[..., 8:-8, 8:-8]).sum() < 0


def test_missing_sites_and_empty_examples_cannot_pull():
    torch.manual_seed(713)
    x = torch.rand(3, 3, 35, 37, requires_grad=True)
    y = torch.rand_like(x)
    mask = torch.rand_like(x) > 0.8
    mask[0] = False
    teacher = torch.where(mask, y, float("nan")).requires_grad_()
    dirty = torch.where(mask, y, float("nan"))
    loss = projected_teacher_loss(x, teacher, batch(dirty, mask))
    loss.backward()
    assert teacher.grad is None
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    assert (x.grad[~mask] == 0).all() and x.grad.abs().sum() > 0
    assert (x.grad * (y - x)).sum() < 0


def test_exact_student_and_opposed_teacher_have_zero_force():
    torch.manual_seed(491)
    x = torch.randn(1, 3, 39, 44, requires_grad=True)
    target = torch.randn_like(x)
    for truth, correction in [(x.detach(), torch.randn_like(x)), (target, x.detach() - target)]:
        loss = projected_teacher_loss(x, x.detach() + correction, batch(truth))
        assert loss.item() == 0
        assert torch.autograd.grad(loss, x)[0].count_nonzero() == 0
