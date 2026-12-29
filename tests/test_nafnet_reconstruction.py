import fcntl
import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nafnet_block_screen as pruning
import run_nafnet_detail as queue
import run_nafnet_reconstruction as follow
from nafnet_continuation_data import read, schedule
from nafnet_detail_data import detail_domain, stage_plan
from nafnet_directional_training import edge_chart, optical_batch, optical_profile_stages
from train_nafnet_detail import teacher_weight

from demosaic.directional_nafnet import DirectionalNAFNet
from demosaic.unified_gat import signed_gat


def test_matched_windows_profiles_and_restored_photo_slots():
    cfg = read(queue.CONFIG)
    film, multi, profiles, sustain = [
        stage_plan(cfg, name) for name in ("film", *cfg["reconstruction"])
    ]
    assert multi == {**film, **cfg["multiscale"]}
    assert profiles == {**multi, **cfg["profiles"]}
    assert sustain["reference_blocks"] == film["student_blocks"]
    assert "student_blocks" not in sustain
    assert sustain["teacher_sha256"] == film["teacher_sha256"]
    assert schedule(sustain, 40000)[0] == 256
    assert schedule(sustain, 48000) == (320, sustain["lr_floor"])
    assert teacher_weight(sustain, 8001, False) == 0
    assert sustain["steps"] * sustain["batch"] == 1152000
    domains = [
        detail_domain(i, sustain["seed"] + (320000 + i) * 8192, True, restore_photo_share=True)
        for i in range(1, 48001)
    ]
    assert domains[:12000].count("photo") == 3944
    assert Counter(domains) == {
        "photo": 15836,
        "optical": 12000,
        "paired": 5760,
        "pixelshift": 1440,
        "flat": 960,
        "native": 1440,
        "repeat": 5840,
        "strand": 2365,
        "fine": 2359,
    }


def test_symmetric_sensor_windows():
    def group():
        return [SimpleNamespace(sca=[SimpleNamespace()]) for _ in range(2)]

    trunk = SimpleNamespace(
        encoders=[group() for _ in range(4)],
        middle_blks=group(),
        decoders=[group() for _ in range(4)],
    )
    model = SimpleNamespace(backbone=trunk)
    DirectionalNAFNet.set_pool_windows(model, [64, 64, 64, 128, 128])
    for i, group in enumerate(pruning.block_groups(model)):
        assert all(b.sca[0].window == (64, 32, 16, 16, 8, 16, 16, 32, 64)[i] for b in group)
    for bad in ([64] * 4, [32] * 5, None):
        with pytest.raises(ValueError):
            DirectionalNAFNet.set_pool_windows(model, bad)


def test_optical_charts_are_keyed_and_keep_matched_bayer_samples():
    src = SimpleNamespace(
        sampler=SimpleNamespace(seed=20261223),
        photos=lambda *a, **kw: torch.full((2, 96, 96, 3), 8192, dtype=torch.int32),
        tails=SimpleNamespace(apply=lambda *a, **kw: None),
    )
    before = optical_batch(src, 28, 0, 4, 48, 24)
    normal = optical_batch(src, 28, 0, 4, 48, 24, edge_chart_every=8)
    assert torch.equal(before["raw"], normal["raw"])
    chart = optical_batch(src, 32, 0, 4, 48, 24, edge_chart_every=8)
    assert chart["domain"].startswith("chart-")
    assert torch.equal(chart["raw"][:2], chart["raw"][2:])
    assert chart["shared_psf"] and chart["target"].isfinite().all()
    assert torch.equal(
        chart["raw"], optical_batch(src, 32, 0, 4, 48, 24, edge_chart_every=8)["raw"]
    )


def test_profile_loss_respects_real_structure_and_ignores_peak_on_other_row():
    image = torch.zeros(4, 96, 96, 3, dtype=torch.int32)
    chart = edge_chart(image, torch.Generator().manual_seed(84))
    assert chart.min() > 0 and chart.max() < 65535
    assert torch.equal(chart, edge_chart(image, torch.Generator().manual_seed(84)))
    target = torch.full((2, 3, 48, 48), 0.1)
    target[0, :, :, 24:] = 0.5
    target[1, :, :, 24:] = 0.75
    target[:, :, 23, 25] = 0.9
    b = {
        "target": target,
        "shot": torch.full((2,), 1e-4),
        "read": torch.full((2,), 2e-8),
        "shared_psf": True,
    }
    z = signed_gat(target, b["shot"], b["read"])
    base = z[:1].repeat(2, 1, 1, 1)
    assert optical_profile_stages(z, {"base": base}, b) == 0
    base[0, 1, 24, 25] += 0.02
    z[1, 1, 24, 25] += 0.02
    cost = optical_profile_stages(z.requires_grad_(), {"base": base.requires_grad_()}, b)
    cost.backward()
    assert cost > 0 and base.grad[0, 1, 24, 25] > 0 and z.grad[1, 1, 24, 25] > 0
    with pytest.raises(ValueError):
        optical_profile_stages(z, {"base": base}, {**b, "shared_psf": False})


def test_block_ranking_keeps_depth_and_reverts_on_failed_confirmation(monkeypatch):
    cfg = read(queue.CONFIG)
    plan = stage_plan(cfg, "sustain")
    groups = [torch.nn.Sequential(*[torch.nn.ReLU() for _ in range(i)]) for i in (2, 2, 4, 8, 12)]
    model = SimpleNamespace(set_pool_windows=lambda windows: None)
    monkeypatch.setattr(pruning, "block_groups", lambda _: groups)
    monkeypatch.setattr(pruning, "block_ms", lambda *args: 1.0)
    src = SimpleNamespace(batch=lambda step, *args: step)
    for delta in (-1, 1):
        scores = iter([38.0, *[38 - i * 0.01 for i in range(20)], 37.5, 37.5 + delta])
        monkeypatch.setattr(pruning, "score", lambda *args, scores=scores: next(scores))
        result = pruning.screen(model, src, plan)
        assert result["proposal"][3:5] == [[4, 5, 6, 7], [6, 7, 8, 9, 10, 11]]
        assert result["selected"] == (plan["reference_blocks"] if delta < 0 else result["proposal"])
        assert all(isinstance(block, torch.nn.ReLU) for group in groups for block in group)


def test_requires_pilot_lock_release_and_success_before_reconstruction(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    for name in cfg["reconstruction"]:
        f = tmp_path / (name + "-native-source")
        f.mkdir()
        (f / "configs").symlink_to(Path("configs").resolve())
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue, "RECONSTRUCTION", False)
    monkeypatch.setattr(queue, "FOLLOWUPS", False)
    calls = []
    waiting = threading.Event()
    status = tmp_path / "pilot-status.json"
    queue.publish(status, {"state": "failed"})
    monkeypatch.setattr(queue, "status", lambda *a, **kw: waiting.set())

    def retry(_):
        with (tmp_path / "queue.lock").open("a") as predecessor:
            fcntl.flock(predecessor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not calls
            queue.publish(status, {"state": follow.DONE})

    monkeypatch.setattr(follow, "time", SimpleNamespace(sleep=retry))
    monkeypatch.setattr(follow, "verified_teacher", lambda cfg: queue.CONFIG)
    monkeypatch.setattr(follow, "run", lambda *args: calls.append("preflight"))
    monkeypatch.setattr(queue, "run_stage", lambda cfg, name, *args: calls.append(name))
    with (tmp_path / "queue.lock").open("a") as predecessor:
        fcntl.flock(predecessor, fcntl.LOCK_EX)
        worker = threading.Thread(target=follow.supervise, daemon=True)
        worker.start()
        assert waiting.wait(3) and not calls
        with pytest.raises(BlockingIOError):
            follow.supervise()
    worker.join(4)
    assert not worker.is_alive()
    assert calls == ["preflight", "multiscale", "profiles", "sustain"]


def test_pilot_handoff_rechecks_each_checkpoint_and_report(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    sha = cfg["selective"]["teacher_sha256"]
    endpoints = {"nafnet-directional": (tmp_path / "teacher", sha, {}, {})}
    for stage in cfg["pilots"]:
        plan = stage_plan(cfg, stage)
        ck = tmp_path / (stage + ".safetensors")
        report = tmp_path / (stage + ".md")
        report.touch()
        endpoints[plan["run_name"]] = (ck, stage, {**plan, "parent_ema_sha256": sha}, {})
        queue.publish(
            tmp_path / (queue.label(ck) + "-review.json"),
            {"report": str(report), "checkpoint": stage},
        )
    monkeypatch.setattr(follow, "parent_endpoint", lambda folder, step: endpoints[folder.name])
    assert follow.verified_teacher(cfg) == tmp_path / "teacher"
    (tmp_path / "balance.md").unlink()
    with pytest.raises(ValueError, match="balance"):
        follow.verified_teacher(cfg)


def test_capacity_trials_keep_matched_training_and_independent_plans():
    cfg = read(queue.CONFIG)
    control = stage_plan(cfg, "generalbase")
    deeper = stage_plan(cfg, "general28")
    blocks = control["student_blocks"].copy()
    assert blocks[3] == [0, 1, 2, 7]
    blocks[3] = [0, 1, 2, 3, 6, 7]
    assert deeper == {**control, "student_blocks": blocks, "run_name": "nafnet-general28"}
    assert stage_plan(cfg, "gentle28") == {
        **deeper,
        "lr_peak": deeper["lr_peak"] / 2,
        "run_name": "nafnet-gentle28",
    }
    assert stage_plan(cfg, "general4") == {
        **control,
        "sensor_architecture": {**control["sensor_architecture"], "scales": 4},
        "run_name": "nafnet-general4",
    }
    assert cfg == read(queue.CONFIG)
    assert stage_plan(cfg, "generalbase") == control


def test_priority_orders_work_without_changing_the_recipe_hierarchy(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    monkeypatch.setattr(queue, "PRIORITY", True)
    monkeypatch.setattr(queue, "FOLLOWUPS", True)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    teacher = queue.CONFIG
    monkeypatch.setattr(follow, "verified_teacher", lambda cfg: teacher)
    events = []
    monkeypatch.setattr(follow, "replay_exports", lambda cfg: events.append("graph"))
    monkeypatch.setattr(follow, "run", lambda cmd, log: events.append("probe-" + cmd[-1]))

    def record(cfg, stage, parent, pending, *, through_first_snapshot=False):
        assert parent == teacher
        events.append(("preview-" if through_first_snapshot else "") + stage)

    monkeypatch.setattr(queue, "run_stage", record)
    assert follow.group()[1] == "pilot"
    planned = follow.stages(cfg, "priority")
    with pytest.raises(ValueError, match="every post-FiLM"):
        follow.stages({**cfg, "sensor_trials": cfg["sensor_trials"][:-1]}, "priority")
    follow.execute(cfg)
    assert events[:8] == [
        "graph",
        "multiscale",
        "probe-generalbase",
        "probe-innovation",
        "preview-generalbase",
        "preview-innovation",
        "generalbase",
        "innovation",
    ]
    assert [event for event in events if event in planned] == planned
    assert planned == [
        "multiscale",
        "generalbase",
        "innovation",
        "general28",
        "gentle28",
        "general4",
    ]
    assert set(follow.DEFERRED).isdisjoint(planned)
    assert (
        events.index("preview-general28")
        < events.index("preview-gentle28")
        < events.index("general28")
    )
    assert sum(stage_plan(cfg, stage)["steps"] for stage in follow.DEFERRED) == 144000
    assert read(tmp_path / "priority-status.json")["state"] == follow.DONE
    assert not (tmp_path / "reconstruction-status.json").exists()
