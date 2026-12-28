import fcntl
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_nafnet_detail as queue
import run_nafnet_reconstruction as handoff
from nafnet_continuation_data import read
from nafnet_detail_data import stage_plan
from sensor_supervision import attach_mosaic_head, detector_target, with_mosaic_loss
from train_nafnet_detail import feature_risk

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.sensor_architecture import OverlappingMean, configure_sensor
from demosaic.sensor_decoder import (
    EdgeProfile,
    LocalFit,
    NoiseContext,
    SensorDecoder,
    monotone_step,
)


@pytest.mark.parametrize("level", range(5))
def test_overlap_is_same_average_including_edges(level):
    s = 32 >> level
    x = torch.randn(1, 2, 10 * s, 12 * s, dtype=torch.float64)
    x[0, 0].fill_(1)
    expected = F.avg_pool2d(x, 3 * s, s, s, count_include_pad=False)
    torch.testing.assert_close(OverlappingMean(level)(x), expected, atol=1e-12, rtol=0)


def test_profiles_preserve_order_endpoints_and_reject_a_line():
    p = torch.linspace(0, 1, 65)
    y = monotone_step(p, torch.tensor(2.0))
    assert (y[1:] >= y[:-1]).all() and y[0] == 0 and y[-1] == 1
    assert y[16] < p[16] and y[32] == p[32] and y[48] > p[48]
    x = torch.zeros(1, 3, 12, 20)
    x[:, :, :, 10] = 1
    edge = EdgeProfile()
    z = torch.tensor(1e-5)
    r, gate = edge(x, x, z, z, torch.ones(1, 3, 1, 1))
    assert torch.equal(r, x) and (gate[..., 10] == 0).all()


@pytest.mark.parametrize("pattern", PATTERNS)
def test_physical_fit_recovers_color_phase_without_copying_green(pattern):
    colors = color_indices(pattern)[None]
    raw = torch.full((1, 3, 48, 48), 0.2)
    u = torch.arange(48) * (math.pi / 3)
    reference = 0.04 * (u + 0.27).cos()
    raw[:, 0] += 0.04 * (u + 0.27 - math.pi / 3).cos()
    raw[:, 1] += 0.04 * (u - 1.0).cos()
    raw = mosaic(raw, colors)
    valid = torch.ones_like(raw, dtype=torch.bool)
    flow = torch.tensor([1.0, 0, 0, 0]).reshape(1, 4, 1, 1)
    model = LocalFit()

    def run(x, mask):
        return model.estimate(
            x, colors, mask, torch.tensor(0.0), torch.tensor(1e-6), flow, torch.zeros(1, 3, 1, 1)
        )

    signed, score = run(raw, valid)
    assert (signed[0, 0, 0, 10, 8:-8] - reference[8:-8]).abs().max() < 0.002
    assert score[0, 0, 0, 10, 10] > 1000 and score[0, 2].max() < 1
    # A distant change cannot supply new local phase or orientation.
    other = raw.clone()
    other[..., 16:] = 0.9
    alt = run(other, valid)
    for before, after in zip((signed, score), alt, strict=True):
        assert torch.equal(before[..., :20], after[..., :20])
    assert not run(raw, ~valid)[1].any()


def test_noiseless_and_clipped_cores_keep_their_reconstruction():
    decoder = SensorDecoder("context")
    z = torch.rand(2, 3, 48, 64)
    raw = torch.rand(2, 4, 24, 32)
    colors = torch.tensor([[0, 1, 1, 2], [1, 2, 0, 1]])
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[1] = False
    noise = torch.tensor([0.0, 0.001])[:, None, None, None]
    out = decoder(
        z, z, raw, colors, valid, noise, noise, torch.zeros(1, 4, 1, 1), torch.ones(1, 3, 1, 1)
    )
    assert torch.equal(out, z)
    ctx = NoiseContext()
    assert torch.equal(ctx(raw, noise, noise), torch.full_like(z[:, :1], 0.75))
    with torch.no_grad():
        ctx.net[-1].bias.fill_(-100.0)
    assert ctx(raw, noise, noise).min() >= 0.5


@pytest.mark.parametrize("phase", [1, 2])
def test_cross_validate_green_phase_withheld_before_noise_estimation(phase):
    colors = torch.tensor([[0, 1, 1, 2]])
    wave = 0.025 * (torch.arange(48) * math.pi / 3 + 0.5).cos()
    raw = mosaic((0.15 + wave).expand(1, 3, 48, 48), colors)
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[:, phase] = False
    model = LocalFit()

    def fit(x):
        return model.estimate(
            x,
            colors,
            valid,
            torch.tensor(1e-4),
            torch.tensor(1e-6),
            torch.zeros(1, 4, 1, 1),
            torch.zeros(1, 3, 1, 1),
        )

    signed, score = fit(raw)
    raw[:, phase] = 4.0
    other = fit(raw)
    assert torch.equal(signed, other[0]) and torch.equal(score, other[1])
    y, x = 8 + phase // 2, 8 + phase % 2
    assert (signed[0, 1, 0, y, x:-8:2] - wave[x:-8:2]).abs().max() < 0.002
    assert (score[0, 1, 0, y, x:-8:2] > 12).all()


def test_detector_supervision_uses_true_sensor_targets_and_skips_real_and_clipped():
    m = torch.nn.Module()
    m.backbone = torch.nn.Module()
    m.backbone.ending = torch.nn.Conv2d(64, 3, 1)
    attach_mosaic_head(m)

    def forward():
        return m.backbone.ending(torch.ones(1, 64, 32, 32)).sum() * 0

    x = torch.full((1, 4, 16, 16), 0.05)
    b = {
        "mask": None,
        "raw": x,
        "target": torch.ones(1, 3, 32, 32),
        "shot": torch.tensor([0.001]),
        "read": torch.tensor([1e-6]),
        "saturation_cutoff": 0.9,
        "detector_expectation": x,
        "optical_pair": True,
    }
    assert with_mosaic_loss(m, b, 1, forward) == 0
    b["detector_expectation"] = x * 2
    val = with_mosaic_loss(m, b, 1, forward)
    val.backward()
    assert val > 0 and m.training_mosaic.weight.grad.abs().sum() > 0
    assert not m.backbone.ending._forward_pre_hooks
    assert with_mosaic_loss(m, dict(b, saturation_cutoff=0.04), 1, forward) == 0
    assert detector_target(dict(b, mask=torch.ones_like(x))) is None
    assert detector_target(dict(b, optical_pair=False, domain="pixelshift")) is None


def test_four_scale_transfer_preserves_both_simple_gate_halves():
    from demosaic.backbones.native_nafnet import NAFBlock
    from demosaic.directional_nafnet import DirectionalNAFNet, shrink
    from demosaic.read_likelihood import ReadLikelihood

    model = DirectionalNAFNet(ReadLikelihood(0.001, 3.0))
    plan = stage_plan(read(queue.CONFIG), "combined")
    shrink(model, plan["student_blocks"])
    old = model.backbone.encoders[-1][0].conv1.weight.detach()
    configure_sensor(model, plan["sensor_architecture"])
    model.enable_stage_film()
    assert len(model.backbone.encoders) == 3
    assert sum(isinstance(x, NAFBlock) for x in model.modules()) == 20
    new = model.backbone.middle_blks[0].conv1.weight
    assert torch.equal(new, torch.cat([old[:384, :384], old[512:896, :384]]))
    with pytest.raises(ValueError):
        configure_sensor(model, plan["sensor_architecture"])


def test_padding_alignment_and_shape_guard():
    def features(c, h):
        return {k: torch.ones(1, c, h, h) for k in ("encoder", "middle")}

    assert feature_risk(features(4, 8), features(4, 6)) == 0
    with pytest.raises(ValueError):
        feature_risk(features(4, 8), features(5, 6))


def test_queue_receipts_and_order(monkeypatch, tmp_path):
    cfg = read(queue.CONFIG)
    stages = cfg["sensor_trials"]
    assert len(set(stages)) == len(stages) == 7
    for stage in stages:
        plan = stage_plan(cfg, stage)
        assert "pool_windows" not in plan and plan["steps"] == 12000
        assert plan["teacher_sha256"] == cfg["selective"]["teacher_sha256"]
        slot = tmp_path / (stage + "-native-source")
        slot.mkdir()
        (slot / "configs").symlink_to(Path("configs").resolve())
    monkeypatch.setattr(queue, "SENSOR", True)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue, "FOLLOWUPS", False)
    monkeypatch.setattr(queue, "RECONSTRUCTION", False)
    calls = []
    monkeypatch.setattr(handoff, "verified_teacher", lambda _: queue.CONFIG)
    monkeypatch.setattr(handoff, "run", lambda cmd, *args: calls.append(cmd[-1]))
    monkeypatch.setattr(queue, "run_stage", lambda cfg, name, *args: calls.append(name))
    status = tmp_path / "reconstruction-status.json"
    queue.publish(status, {"state": "failed"})

    def recover(_):
        with (tmp_path / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not calls
            queue.publish(status, {"state": handoff.DONE})

    monkeypatch.setattr(handoff, "time", SimpleNamespace(sleep=recover))
    handoff.supervise()
    assert calls == ["combined", "precision", *stages]
    assert read(tmp_path / "sensor-status.json")["state"] == handoff.DONE
    assert not (tmp_path / "pilot-status.json").exists()
