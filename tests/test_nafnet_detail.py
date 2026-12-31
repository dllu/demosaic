import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nafnet_detail_data import acquire, detail_risk

from demosaic.unified_gat import signed_gat


def sample(repeat, *, offsets=None):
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
        offsets=offsets,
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


def test_explicit_context_policy_is_bound_to_tile_size(tmp_path, monkeypatch):
    import json
    from hashlib import sha256
    from types import SimpleNamespace

    import pytest

    from demosaic.naf_engine import load_native_patch_engines, native_trunk_sources
    from demosaic.unified_backbone import DONORS

    class Logger:
        WARNING = 0

        def __init__(self, level):
            pass

    trt = SimpleNamespace(__version__="test", Logger=Logger, Runtime=lambda log: object())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "test")
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr("demosaic.naf_engine.Engine", lambda *a, **kw: SimpleNamespace(tiles=0))
    state = {"loaded_sha256": "1" * 64}
    for tile, overlap in ((384, 64), (416, 32), (448, 32), (1024, 128)):
        model = SimpleNamespace(family="nafnet", patch_residual=object())
        policy = {}
        blob = str(tile).encode()
        sha = sha256(blob).hexdigest()
        (tmp_path / f"nafnet-{sha[:16]}-test.plan").write_bytes(blob)
        report = {
            "size": tile,
            "single_pass": True,
            "overlap": overlap,
            "narrow_overlap": overlap == 32,
            "checkpoint_sha256": state["loaded_sha256"],
            "family": "nafnet",
            "donor": DONORS["nafnet"],
            "device": "test",
            "trt": "test",
            "torch": str(torch.__version__),
            "trunk_sources": native_trunk_sources(),
            "patch_engines": {f"{tile}x{tile}": {"graph_sha256": sha, "engine_sha256": sha}},
            "rows": [{"input_std": n, "engine": {"rms": 1e-5}} for n in (0.01, 0.25, 0.6)],
        }
        path = tmp_path / "benchmark.json"
        path.write_text(json.dumps(report))
        load_native_patch_engines(tmp_path, model, state, policy, trt)
        assert policy == {
            "tile": tile,
            "overlap": overlap,
            "batch_size": 1,
            "feather_overlap": True,
        }
        assert model.neural_engine.tile == tile and model.sensor_residual is model.patch_residual
        path.write_text(json.dumps({**report, "overlap": 32, "narrow_overlap": False}))
        with pytest.raises(ValueError, match="precision"):
            load_native_patch_engines(tmp_path, model, state, {}, trt)
        path.write_text(json.dumps({**report, "overlap": 32, "narrow_overlap": True}))
        if tile in (384, 416, 448):
            load_native_patch_engines(tmp_path, model, state, policy, trt)
            assert policy["overlap"] == model.native_tile_alignment == 32
        else:
            with pytest.raises(ValueError, match="precision"):
                load_native_patch_engines(tmp_path, model, state, {}, trt)


def test_decentered_rejection_keeps_blind_fallback(monkeypatch):
    import numpy as np

    from demosaic.unified_inference import observation_prior

    monkeypatch.setattr(
        "demosaic.unified_inference.camera_prior",
        lambda *a, **k: (None, {"prior": "blind", "profile": None}),
    )
    monkeypatch.setattr(
        "demosaic.radial_registration.refine_radial", lambda *a, **k: (None, {"counts": [0, 0]})
    )
    monkeypatch.setattr(
        "demosaic.optical_calibration.capture_calibration",
        lambda *a, **k: (object(), {"decentered_selected": [False, False]}),
    )
    field, receipt = observation_prior(
        "test", np.zeros((48, 48)), "RGGB", 0.0, 0.0, "decentered", camera=True, device="cpu"
    )
    assert field is None and receipt["prior"] == "blind" and receipt["profile"] is None


def test_read_offsets_preserve_adc_draw_and_detector_lines():
    from nafnet_detail_data import read_offsets

    plain = sample(True)
    augmented = sample(True, offsets=torch.Generator().manual_seed(17))
    replay = sample(True, offsets=torch.Generator().manual_seed(17))
    for k in ("target", "saturation_cutoff", "wb", "colors", "shot", "read"):
        assert plain[k].equal(augmented[k])
    assert not plain["raw"].equal(augmented["raw"])
    assert replay["raw"].equal(augmented["raw"])
    offsets = read_offsets(plain["raw"], plain["read"], torch.Generator().manual_seed(95))
    dy = offsets.diff(dim=-2)
    dx = offsets.diff(dim=-1)
    torch.testing.assert_close(dy[:, ::2], dy[:, 1::2])
    torch.testing.assert_close(dx[:, :2], dx[:, 2:])
    assert dy.abs().max() > 0 and dx.abs().max() > 0


def test_locality_loss_separates_near_and_distant_responses():
    from nafnet_detail_data import ring_risk

    changed = torch.zeros(1, 1, 224, 224)
    changed[..., 112, 112] = 1
    scale = torch.tensor(0.01)
    leak = torch.zeros(1, 3, 208, 208)
    leak[..., 104, 110] = 0.01
    leak[..., 104, 201] = 0.01
    assert ring_risk(leak, changed, scale) == 0
    for distance in (7, 16, 35, 96):
        leak[..., 104, 104 + distance] = 0.01
    leak.requires_grad_()
    risk = ring_risk(leak, changed, scale)
    assert risk > 0
    risk.backward()
    assert leak.grad.isfinite().all() and leak.grad.count_nonzero() == 12
    b = sample(False)
    z = signed_gat(b["target"], b["shot"], b["read"])
    assert detail_risk(z, b, ring_loss=True) == 0


def test_depth_screen_restores_only_the_two_selected_encoder_blocks():
    import json

    import pytest
    from train_nafnet_detail import DETAIL

    from demosaic.directional_nafnet import DirectionalNAFNet, block_groups, shrink
    from demosaic.read_likelihood import ReadLikelihood

    model = DirectionalNAFNet(ReadLikelihood(0.00075, 3.0))
    selection = json.loads(DETAIL.read_text())["selective"]["student_blocks"]
    original = [list(g) for g in block_groups(model)]
    selection[3] = [0, 1, 2, 3, 6, 7]
    with pytest.raises(ValueError, match="depths"):
        shrink(model, [*selection[:3], selection[3][:-1], *selection[4:]])
    shrink(model, selection)
    assert sum(map(len, block_groups(model))) == 28
    for group, before, keep in zip(block_groups(model), original, selection, strict=True):
        assert list(group) == [before[i] for i in keep]


def test_selective_feature_loss_and_joint_bound():
    import json

    import pytest
    from torch.nn import functional as F
    from train_nafnet_continuation import predict
    from train_nafnet_detail import DETAIL, feature_risk, feature_taps

    from demosaic.directional_nafnet import DirectionalNAFNet, block_groups, shrink
    from demosaic.native_detail import DetailNAFNet
    from demosaic.read_likelihood import ReadLikelihood

    selection = json.loads(DETAIL.read_text())["selective"]["student_blocks"]
    model = DirectionalNAFNet(ReadLikelihood(0.00075, 3.0))
    model.requires_grad_(False)
    model.set_radiometry([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    model.set_electron_anchors([[1.0e-5, 2.0e-9], [0.0035, 1.9e-5]])
    with pytest.raises(ValueError):
        shrink(model, [[0], *selection[1:]])
    with pytest.raises(ValueError):
        shrink(model, [[0, 2], *selection[1:]])
    shrink(model, selection)
    assert [len(x) for x in block_groups(model)] == [2, 2, 4, 4, 6, 2, 2, 2, 2]
    captured = feature_taps(model)
    model.backbone.middle_blks[-1].beta.requires_grad_(True)
    b = sample(True)
    b["sigma"].fill_(1)
    blind = predict(model, b, False)
    target = {k: v.detach() + 0.1 for k, v in captured.items()}
    feature_risk(captured, target).backward()
    assert not captured and not target
    assert model.backbone.middle_blks[-1].beta.grad.abs().sum() > 0
    with torch.no_grad():
        model.optical_head[-1].bias[:3].fill_(5)
        first, base = DetailNAFNet.forward(
            model,
            b["raw"],
            None,
            b["colors"],
            b["wb"],
            b["matrix"],
            blur_sigma=b["sigma"],
            lens_offsets=b["field"],
            prior_present=b["available"],
            return_gat=True,
            return_base=True,
            saturation_cutoff=b["saturation_cutoff"],
        )
        high = F.max_pool2d(base, 5, 1, 2)
        low = -F.max_pool2d(-base, 5, 1, 2)
        margin = 0.005 * (high - low)
        assert (first > high + margin).any()
        model.joint_bound = True
        actual = predict(model, b, True)
        torch.testing.assert_close(actual, first.clamp(low - margin, high + margin))
        assert torch.equal(blind, predict(model, b, False))
