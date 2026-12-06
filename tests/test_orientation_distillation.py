import pytest
import torch
from orientation_distillation import orientation_teacher, transform_field

from demosaic.cfa import mosaic, unpack
from demosaic.self_ensemble import _transform


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("reflected", [False, True])
def test_displacement_matches_transformed_detector_coordinates(turns, reflected):
    domain = torch.arange(8 * 14).reshape(8, 14)
    # The vector at each pixel points to a displaced integer sample. Transform
    # these two absolute locations independently to verify the new vector.
    f = torch.randint(-2, 3, (1, 4, 8, 14)).float()
    field = transform_field(f, turns, reflected)[0]
    rotated = _transform(domain, turns, reflected)
    for c in (0, 2):
        x, y = 6, 3
        dx, dy = f[0, c : c + 2, y, x].int().tolist()
        ry, rx = torch.where(rotated == domain[y, x])
        ty, tx = torch.where(rotated == domain[y + dy, x + dx])
        torch.testing.assert_close(
            field[c : c + 2, ry.item(), rx.item()],
            torch.tensor([tx.item() - rx.item(), ty.item() - ry.item()]).float(),
        )


def test_four_views_restore_raw_and_optics_on_original_grid(monkeypatch):
    import orientation_distillation as module

    torch.manual_seed(8843)
    raw = torch.randn(2, 4, 12, 16)
    colors = torch.tensor([[0, 1, 1, 2], [2, 1, 1, 0]])
    truth = torch.randn(2, 4, 24, 32)
    batch = {"raw": raw, "colors": colors, "truth_field": truth}
    calls = []

    def sensor(teacher, b, **kwargs):
        calls.append(1)
        rgb = unpack(b["raw"]).expand(-1, 3, -1, -1)
        field = b["truth_field"].unflatten(1, (2, 2)).square().sum(2)
        measured = mosaic(rgb, b["colors"])
        return unpack(measured).expand_as(rgb) + field.mean(1, keepdim=True)

    monkeypatch.setattr(module, "teach", sensor)
    reference = sensor(None, batch)
    for seed in (0, 1):
        y = orientation_teacher(None, batch, optical=True, calibrated_psf=False, seed=seed)
        torch.testing.assert_close(y, reference)
    assert len(calls) == 9
