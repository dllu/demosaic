import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_nafnet_deployment as deployment
import nafnet_recovery as rules
import run_nafnet_recovery as runner
from benchmark_nafnet_pilot import batch
from nafnet_continuation_data import read
from nafnet_detail_data import stage_plan
from nafnet_guidance import TrainingE4M3, dual_risk, phase_risk
from train_nafnet_detail import teacher_weight

from demosaic.naf_context import TileAttention
from demosaic.unified_gat import signed_gat


def test_frozen_plan_and_depth(tmp_path, monkeypatch):
    cfg = read(runner.queue.CONFIG)
    original = rules.fingerprint(cfg)
    monkeypatch.setattr(runner, "WORK", tmp_path)
    monkeypatch.setattr(runner, "OUT", tmp_path / "out")
    assert tuple(cfg["recovery_trials"]) == runner.STAGES
    params = {"noise": "flat28", "profile": True}
    for name in ("blend30", "blend36"):
        choice = runner.next_trial(name, params, {}, None)
        runner.record(cfg, name, choice, True, {})
        plan = rules.resolved_plan(cfg, name, tmp_path)
        assert sum(map(len, plan["student_blocks"])) == choice["depth"]
        assert plan["photo_teacher_floor"] == 0.5 and plan["lr_peak"] == 3e-5
        assert plan["flat_highpass_weight"] > 0 and plan["normal_profile_weight"] > 0
        assert runner.record(cfg, name, {}, False, {})["choice"] == choice
    assert rules.fingerprint(cfg) == original
    assert len(stage_plan(cfg, "encoder30")["student_blocks"][4]) == 6
    with pytest.raises(ValueError):
        rules.resolved_plan({**cfg, "seed": 99}, "blend36", tmp_path)
    decision = tmp_path / "blend30.json"
    decision.write_text(json.dumps({**read(decision), "recipe_source_sha256": "stale"}))
    with pytest.raises(ValueError):
        rules.resolved_plan(cfg, "blend30", tmp_path)


def test_fit_budgets_and_guide_inheritance():
    cfg = read(runner.queue.CONFIG)
    choice = {
        "depth": 36,
        "noise": None,
        "profile": False,
        "extras": ["dualguide", "phaseguide"],
        "warm_parent": {"sha256": "test"},
        "rate": 6e-5,
    }
    with pytest.raises(ValueError):
        rules.build_plan(cfg, "fp8fit", {**choice, "input_peaks": {}})
    choice["input_peaks"] = {str(i): 1.0 for i in range(88)}
    for stage in ("starfit", "fp8fit", "longfit"):
        plan = rules.build_plan(cfg, stage, choice)
        assert plan["run_name"] == cfg[stage]["run_name"]
        assert plan["dual_weight"] and plan["phase_weight"]
        assert plan["steps"] == plan["patch_schedule"][-1][0] == 4 * plan["snapshot_every"]
        assert plan["steps"] == (36000 if stage == "longfit" else 3000)
        assert teacher_weight(plan, plan["steps"], False, "photo") == 0.5
        if stage == "starfit":
            assert not plan["mosaic_weight"] and plan["head_only"]


def score(**changes):
    return {
        "photo": 37.4,
        "ordinary": 37.4,
        "known": 54,
        "unseen": 54,
        "iso12800": 30,
        "shadows": 30,
        "repeat": 31.6,
        "peak": 0.068,
        "width": 2.6,
        "spread": 0.052,
        "green": 10.4,
        "chroma": 10.5,
        "fast": True,
        "leakage": 1.5,
        "intact": 0.5,
        "mesh": 0.22,
        "left": 0.13,
        **changes,
    }


def test_selection_requires_a_real_gain_and_protects_detail():
    rows = {
        "general28": score(),
        "noise28": score(repeat=31.616),
        "profile28": score(peak=0.015, spread=0.055),
    }
    assert rules.common_factors(rows) == {"noise": None, "profile": True}
    rows["flat28"] = score(green=4.5, chroma=4.3, shadows=29.999)
    assert rules.common_factors(rows)["noise"] == "flat28"
    assert rules.choose_depth({"a": score(), "b": score(photo=37.6, fast=False)}) == "a"
    assert rules.accept_change("dualguide", score(repeat=31.8), score())
    assert not rules.accept_change("dualguide", score(repeat=31.8, peak=0.1), score())
    assert rules.accept_change("phaseguide", score(left=0.14), score())
    assert not rules.accept_change("phaseguide", score(left=0.14, intact=0.48), score())
    assert not rules.extendable(score(), score())
    assert rules.extendable(score(photo=37.41, ordinary=37.41), score())


def test_guide_estimates_preferences_on_disjoint_reads():
    b = batch("repeat", 48, "cpu")
    gt = signed_gat(b["target"], b["shot"], b["read"])
    z = (gt + 0.03).requires_grad_()
    q = gt.clone()
    d = gt.clone()
    d[2:] += 0.1
    loss = dual_risk(z, b, q, d)
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad[:2].abs().sum() > 0
    assert z.grad[2:].count_nonzero() == 0


def test_phase_and_quiet_repeat_penalty():
    b = batch("fine", 48, "cpu", paired_detail=True)
    gt = signed_gat(b["target"], b["shot"], b["read"])
    assert phase_risk(gt, b).item() < 1e-7
    z = gt.detach().clone()
    z[0] += 0.01 * torch.randn_like(z[0])
    z.requires_grad_()
    loss = phase_risk(z, b)
    loss.backward()
    assert loss > 0 and torch.isfinite(z.grad).all()
    with pytest.raises(ValueError):
        phase_risk(z, {**b, "paired_detail": False})


def test_attention_and_fp8_keep_native_interfaces():
    x = torch.randn(2, 16, 4, 5, requires_grad=True)
    attention = TileAttention(16, 8)
    y = attention(x)
    assert torch.equal(y, x)
    y.sum().backward()
    assert attention.output.weight.grad.abs().sum() > 0
    layer = TrainingE4M3(16, 4, 1)
    layer.register_buffer("input_peak", torch.tensor(3.0), persistent=False)
    layer(x).sum().backward()
    assert torch.isfinite(layer.weight.grad).all()
    assert set(layer.state_dict()) == {"weight", "bias"}


def test_engine_panel_checks_tiles_and_phase(monkeypatch):
    model = SimpleNamespace(neural_engine=SimpleNamespace(tiles=0))
    wrapper = deployment.EnginePanel(model, {"tile": 384})
    wrapper.set_noise(0.01, 0.001)

    def restore(m, raw, phase, **kwargs):
        assert raw.shape == (256, 256) and kwargs["shot"] == 0.01
        m.neural_engine.tiles += 1
        return raw.expand(3, -1, -1), {"tiles": 1}

    args = (
        torch.zeros(4, 4, 128, 128),
        None,
        torch.zeros(4, 4),
        torch.ones(4, 3),
        torch.zeros(4, 3, 3),
    )
    monkeypatch.setattr(deployment, "restore_tiled", restore)
    assert wrapper(*args).shape == (4, 3, 256, 256)
    monkeypatch.setattr(deployment, "restore_tiled", lambda *a, **kw: (None, {"tiles": 1}))
    with pytest.raises(RuntimeError):
        wrapper(*args)


@pytest.mark.parametrize("qualifies", [True, False])
def test_queue_selection_and_resume(monkeypatch, tmp_path, qualifies):
    cfg = read(runner.queue.CONFIG)
    monkeypatch.setattr(runner, "WORK", tmp_path)
    monkeypatch.setattr(runner, "OUT", tmp_path / "out")
    runner.OUT.mkdir()
    monkeypatch.setattr(runner.probes, "OUT", tmp_path / "out")
    monkeypatch.setattr(runner, "checkpoint", lambda cfg, stage: Path(stage))
    monkeypatch.setattr(
        runner,
        "digest",
        lambda path: rules.digest(path) if path.is_file() else cfg["selective"]["teacher_sha256"],
    )
    monkeypatch.setattr(runner, "panel", lambda *args: {})
    key = "384-e4m3"
    timing = {
        "eligible": [key] if qualifies else [],
        "layouts": {key: {"seconds": {"cab": 28.0, "platform": 28.1}}},
    }
    dep = {"speed": timing, "panels": {"384": {"photo": 37.5}, key: {"photo": 37.48}}}
    monkeypatch.setattr(runner, "evaluate_layouts", lambda *a, **kw: dep)
    monkeypatch.setattr(runner, "prepare", lambda *a, **kw: (Path("init"), "sha"))
    monkeypatch.setattr(runner.probes, "geometry", lambda *a: None)
    monkeypatch.setattr(runner.probes, "speed_decision", lambda *a: timing)
    if qualifies:
        folder = runner.OUT / "blend36/tile-384-e4m3"
        folder.mkdir(parents=True)
        runner.publish(
            folder / "engine.json",
            {"deep_fp8": {"scales": {str(i): {"input": 0.005} for i in range(88)}}},
        )

    def fake_score(ck, *args):
        if ck.name == "early":
            return score(photo=37.35, ordinary=37.35)
        return score(deployment=dep, fast=qualifies)

    monkeypatch.setattr(runner, "metrics", fake_score)
    monkeypatch.setattr(runner, "check_gradients", lambda *a: None)
    monkeypatch.setattr(runner.probes, "paired_curve", lambda *a: None)
    monkeypatch.setattr(runner.probes, "intermediate", lambda *a: Path("early"))
    monkeypatch.setattr(runner.queue, "status", lambda *a, **k: None)
    monkeypatch.setattr(
        runner,
        "parent_endpoint",
        lambda *a: (Path("blend30"), cfg["selective"]["teacher_sha256"], {}, {}),
    )
    seen = []

    def stage(cfg, name, *a, **kw):
        seen.append(name)
        return Path(name) / name

    monkeypatch.setattr(runner.queue, "run_stage", stage)
    predecessor = {
        "completed": ["general28", *cfg["refinement_trials"], "encoder30"],
        "skipped": ["flat28", "synthesis"],
    }
    for _ in range(2):
        seen.clear()
        runner.execute(cfg, predecessor)
        assert seen == (
            list(runner.STAGES)
            if qualifies
            else ["blend30", "blend36", "ratecheck", "dualguide", "phaseguide", "starfit"]
        )
        assert read(tmp_path / "starfit.json")["choice"]["warm_parent"]["run_name"] == "blend30"
        assert read(tmp_path / "longfit.json")["run"] is qualifies


def test_full_frame_public_control_bindings(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner.probes, "OUT", tmp_path)
    monkeypatch.setattr(runner.queue, "status", lambda *a, **kw: None)
    monkeypatch.setattr(runner.queue, "wait_if_paused", lambda: None)
    ck = tmp_path / "model.safetensors"
    ck.write_bytes(b"weights")
    folder = tmp_path / ck.stem / "tile-384-e4m3"
    folder.mkdir(parents=True)
    engine = folder / "engine.json"
    runner.publish(engine, {})
    for scene in ("cab", "platform"):
        runner.publish(
            folder / (scene + "-graph.json"),
            {"source_sha256": scene, "exports": [{"mode": "unified", "tiff_sha256": "unified"}]},
        )

    def timer(args, log):
        assert "--both-controls" in args and "--deep-fp8" in args
        scene = args[args.index("--scene") + 1]
        exports = [
            {"mode": k, "checkpoint": v, "tiff_sha256": k}
            for k, v in [
                ("quality", runner.MODES["quality"].sha256),
                ("quality2", runner.QUALITY2_SHA256),
                ("unified", rules.digest(ck)),
            ]
        ]
        runner.publish(
            args[2],
            {
                "scene": scene,
                "source_sha256": scene,
                "checkpoint": rules.digest(ck),
                "benchmark_sha256": rules.digest(engine),
                "exports": exports + exports[::-1],
                "status": "completed paired full-frame exports",
            },
        )

    monkeypatch.setattr(runner, "run", timer)
    runner.compare_public(ck, "384-e4m3")
    path = tmp_path / "public/model/384-e4m3/cab.json"
    data = read(path)
    data["exports"][1]["checkpoint"] = "wrong quality2"
    runner.publish(path, data)
    with pytest.raises(ValueError, match="quality2"):
        runner.compare_public(ck, "384-e4m3")
