import numpy as np
import torch
from naf_sensor_training import continuous_sensor_profile
from radiance_distillation import imitation_weight, masked_imitation, supported_teacher_sites
from train_spectral_ca import PROFILES


def test_teacher_mask_covers_detector_clipping_and_reference_white_in_native_coordinates():
    n = 40
    target = torch.full((1, 3, n, n), 0.2)
    raw = torch.zeros(1, 4, n // 2, n // 2)
    raw[:, 2, 5, 5] = 0.91
    target[:, 0, 23, 23] = 0.6
    batch = dict(raw=raw, target=target, saturation_cutoff=0.9, mask=None,
                 wb=torch.tensor([[2., 1., 1.]]), matrix=torch.eye(3)[None])
    expected = torch.ones(1, 1, n, n, dtype=torch.bool)
    expected[..., 8:16, 8:16] = False
    expected[..., 16:24, 16:24] = False
    assert torch.equal(supported_teacher_sites(batch), expected)
    student = torch.ones_like(target, requires_grad=True)
    teacher = torch.zeros_like(target)
    masked_imitation(student, teacher, expected, torch.tensor([0.1])).backward()
    assert student.grad[..., 16:24, 16:24].count_nonzero() == 0
    assert (student.grad[..., 24:32, 24:32] > 0).all()
    batch['mask'] = torch.zeros_like(target, dtype=torch.bool)
    batch['mask'][:, 0, 20, 20] = True
    # The sparse measured target describes one color at this site.
    assert torch.equal(supported_teacher_sites(batch), batch['mask'])
    assert masked_imitation(student, teacher, torch.zeros_like(expected), torch.ones(1)) == 0


def test_noise_range_and_teacher_fade_preserve_calibrated_draws_and_zero_noise():
    assert [imitation_weight(i, (16000,18000)) for i in (8000,16000,17000,18000,25000)] == [1,1,.5,0,0]
    assert continuous_sensor_profile(0,33,wide_read=True) == PROFILES[0]
    active=[]
    fixed=0
    for seed in range(512):
        base=continuous_sensor_profile(3,seed)
        shot,read=continuous_sensor_profile(3,seed,wide_read=True)
        assert base[0] == shot
        if base == PROFILES[3]:
            assert (shot,read) == base
            fixed+=1
        else:
            active.append(np.sqrt(read)/shot)
    assert fixed > 100 and min(active) < .56 and 11 < max(active) <= 12
