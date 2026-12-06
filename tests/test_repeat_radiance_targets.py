"""Reference-white rendering and physical highlights on a shared sensor reading."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_radiance_targets import score_domains


def test_physical_and_display_white_with_nontrivial_camera():
    wb = torch.tensor([[1.8, 1, 1.25]])
    inv = torch.tensor([[[0.8, 0.2, 0], [0.1, 0.9, 0], [0.1, 0.05, 0.85]]])
    rgb = torch.tensor([[[[1.4, .4]], [[.6, .2]], [[.2, .1]]]])
    convert = lambda x: torch.einsum("bij,bjhw->bihw", inv, x) / wb[:, :, None, None]
    physical, white = convert(rgb), convert(rgb.clamp(0, 1))
    perfect = score_domains(physical.expand(6, -1, -1, -1), physical, white, wb, inv.inverse(), inv)
    assert perfect["physical"]["error"] == 0
    assert perfect["common_bounded_render"]["error"] < 1e-12
    white_only = score_domains(white.expand(6, -1, -1, -1), physical, white, wb, inv.inverse(), inv)
    assert white_only["physical"]["error"] > 1e-3
    assert white_only["common_bounded_render"]["error"] < 1e-12
