from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from material_partition_training import material_partition_loss


def test_cancelling_paths_are_identifiable_with_fixed_rgb_and_either_material_polarity():
    side = 96
    x = torch.arange(side)[None, None, None, :]
    y = torch.arange(side)[None, None, :, None]
    wave = torch.cos(x * 0.65 + y * 0.44) * 0.04
    colors = torch.tensor([1.0, -0.7, 0.5])[:, None, None]
    inside = wave * (x < 48) * colors
    exterior = wave * (x >= 54) * (x < 66) * colors
    zero = torch.zeros_like(inside)
    exposure = torch.cat((zero, inside, zero, inside))
    escaped = torch.cat((zero, exterior, zero, exterior))
    truth = 0.13 + exposure
    sampled = torch.nn.functional.pixel_unshuffle(truth[:, :1], 2)
    batch = dict(target=truth, detector_expectation=sampled, shot=torch.full((4,), 0.001), read=torch.full((4,), 4e-6))

    def loss(base, measured):
        return material_partition_loss(dict(base_radiance=base, measured_band=measured, unit_band=exposure), batch)

    clean = loss(0.13 + 0.5 * exposure, 0.5 * exposure)
    amplitude = torch.tensor(0.5, requires_grad=True)
    opposite = loss(0.13 - amplitude * exposure, (1 + amplitude) * exposure)
    escaped_loss = loss(0.13 + 0.5 * exposure - escaped, 0.5 * exposure + escaped)
    assert clean < 1e-8 and opposite > clean + 0.05 and escaped_loss > clean + 0.05
    opposite.backward()
    assert amplitude.grad > 0


def test_absent_measured_carrier_and_flat_exposure_have_zero_cost():
    image = torch.full((8, 3, 64, 80), 0.02)
    zeros = torch.zeros_like(image)
    base = image.clone().requires_grad_()
    value = material_partition_loss(
        dict(base_radiance=base, measured_band=zeros, unit_band=zeros),
        dict(target=image, detector_expectation=zeros[:, :1, ::2, ::2].expand(-1, 4, -1, -1),
             shot=torch.zeros(8), read=torch.zeros(8)),
    )
    value.backward()
    assert value == 0 and torch.count_nonzero(base.grad) == 0
