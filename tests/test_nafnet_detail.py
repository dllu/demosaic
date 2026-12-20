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


def test_optical_model_and_compact_readout():

    from nafnet_directional_training import optical_risk, rank_blocks
    from paired_optical_training import optical_pair
    from train_nafnet_continuation import predict
    from unified_frame_training import calibrate_adc

    from demosaic.directional_nafnet import DirectionalNAFNet, block_groups, shrink
    from demosaic.native_detail import DetailNAFNet
    from demosaic.read_likelihood import ReadLikelihood

    g = torch.Generator().manual_seed(177)
    photo = torch.randint(0, 65536, (1, 96, 96, 3), generator=g)
    b = optical_pair(
        photo, 48, g, 0.00045, 4e-7, pupil_model="field", decentered=True, shared_psf=True
    )
    calibrate_adc(b, g, states=2)
    assert b["raw"][0].equal(b["raw"][1])
    assert b["truth_field"].shape == (2, 4, 48, 48)
    z = signed_gat(b["target"], b["shot"], b["read"])
    assert optical_risk(z, b) < 1e-6
    model = DirectionalNAFNet(ReadLikelihood(0.00075, 3.0))
    model.requires_grad_(False)
    model.directional_head.requires_grad_(True)
    model.set_radiometry([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    model.set_electron_anchors([[1.0e-5, 2.0e-9], [0.0035, 1.9e-5]])
    model.set_noise(b["shot"], b["read"])
    kwargs = {
        "lens_offsets": b["field"],
        "prior_present": b["available"],
        "blur_sigma": b["sigma"],
        "return_gat": True,
        "saturation_cutoff": b["saturation_cutoff"],
    }
    reference = DetailNAFNet.forward(
        model, b["raw"], None, b["colors"], b["wb"], b["matrix"], **kwargs
    )
    restored = predict(model, b, True)
    torch.testing.assert_close(reference, restored, rtol=0, atol=0)
    optical_risk(restored, b).backward()
    assert model.directional_head[-1].weight.grad.abs().sum() > 0
    indices = rank_blocks(model, [b])
    shrink(model, indices)
    assert [len(x) for x in block_groups(model)] == [1, 1, 2, 4, 6, 1, 1, 1, 1]
    assert predict(model, b, True).isfinite().all()
