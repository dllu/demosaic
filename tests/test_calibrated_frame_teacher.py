import torch
from calibrated_frame_teacher import frame_target, frame_teacher_loss
from projected_distillation import projected_teacher_loss

from demosaic.unified_gat import signed_gat


def test_paired_response_ignores_common_prediction_bias():
    torch.manual_seed(421)
    base = 0.1 + torch.rand(2, 3, 48, 40)
    gt = torch.cat((base, base + 0.04 * torch.sin(base * 19)))
    shot = torch.full((4,), 1e-4)
    read = torch.full((4,), 1e-6)
    b = {"target": gt, "shot": shot, "read": read, "shared_psf": True}
    target = signed_gat(gt, shot, read)
    common = torch.randn_like(base) * 0.018
    student = (target + torch.cat((common, common))).requires_grad_()
    ordinary = projected_teacher_loss(student, target, b)
    paired = frame_teacher_loss(student, target, b)
    torch.testing.assert_close(paired, ordinary * 0.5)
    paired.backward()
    assert student.grad.isfinite().all() and student.grad.abs().sum() > 0


def test_paired_psf_response_retains_the_two_opposite_edge_lobes():
    base = torch.full((1, 3, 40, 32), 0.23)
    sharp = base.clone()
    sharp[..., 14:17] -= 0.1
    sharp[..., 17:20] += 0.1
    gt = torch.cat((base, sharp))
    shot, read = torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])
    b = {"target": gt, "shot": shot, "read": read, "shared_psf": True}
    target = signed_gat(gt, shot, read)
    student = target[:1].repeat(2, 1, 1, 1).requires_grad_()
    frame_teacher_loss(student, target, b).backward()
    assert student.grad[1, :, 10:-10, 14:17].mean() > 0
    assert student.grad[1, :, 10:-10, 17:20].mean() < 0
    assert frame_teacher_loss(target, target, b).abs() < 1e-8


def test_teacher_receives_actual_calibration_at_all_four_sites():
    class Teacher:
        def set_noise(self, shot, read):
            assert shot is b["shot"] and read is b["read"]

        def __call__(self, raw, unused, colors, wb, matrix, **kw):
            assert raw is b["raw"] and colors is b["colors"]
            assert kw["lens_offsets"] is b["truth_field"]
            assert kw["blur_sigma"] is b["sigma"]
            assert kw["sensor_frame"] is b["sensor_frame"]
            assert kw["saturation_cutoff"] is b["saturation_cutoff"]
            assert kw["return_gat"] and not torch.is_grad_enabled()
            return raw

    b = {
        k: torch.ones(2)
        for k in (
            "raw",
            "colors",
            "shot",
            "read",
            "wb",
            "matrix",
            "truth_field",
            "sigma",
            "sensor_frame",
            "saturation_cutoff",
        )
    }
    torch.testing.assert_close(frame_target(Teacher(), b), b["raw"])
