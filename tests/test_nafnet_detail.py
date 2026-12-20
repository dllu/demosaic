import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nafnet_detail_data import acquire, detail_risk

from demosaic.unified_gat import signed_gat


def sample(repeat):
    g = torch.Generator().manual_seed(30947)
    n = 1 if repeat else 2
    rgb = torch.rand(n, 3, 64, 64, generator=g) * 0.2
    return acquire(
        rgb,
        torch.tensor([[0, 1, 1, 2]]).expand(n, -1),
        torch.ones(n, 3),
        torch.eye(3).expand(n, -1, -1),
        (0.0011, 2e-6),
        g,
        None,
        repeat=repeat,
    )


def test_independent_noise_shared_scene():
    b = sample(True)
    for k in ("target", "saturation_cutoff", "wb", "colors"):
        assert b[k].equal(b[k][:1].expand_as(b[k]))
    assert not torch.equal(b["raw"][0], b["raw"][1])
    z = signed_gat(b["target"], b["shot"], b["read"])
    assert detail_risk(z, b) == 0
    assert detail_risk(z + 0.01, b) > 0
    assert detail_risk(z + torch.tensor([1.0, -1.0, 1.0, -1.0])[:, None, None, None] * 0.01, b) > 0


def test_strand_change_preserves_codes_outside_support():
    b = sample(False)
    a, c = b["detector_expectation"].chunk(2)
    x, y = b["raw"].chunk(2)
    assert (a != c).any() and (a == c).float().mean() > 0.5
    assert x[a == c].equal(y[a == c])
    z = signed_gat(b["target"], b["shot"], b["read"])
    assert detail_risk(z, b) == 0
    assert detail_risk(torch.zeros_like(z), b) > 0
    with_leak = z.clone()
    with_leak[:2, ..., 9:12, 9:12] += 0.01
    assert detail_risk(with_leak, b) > 0
