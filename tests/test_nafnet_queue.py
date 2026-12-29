import fcntl
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_nafnet_detail as queue
import run_native_bakeoff as bakeoff
from nafnet_continuation_data import read, schedule
from nafnet_detail_data import stage_plan


def test_matched_students_wait_for_original_and_share_one_teacher(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    teacher = tmp_path / "teacher"
    sha = cfg["selective"]["teacher_sha256"]
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue, "FOLLOWUPS", True)
    monkeypatch.setattr(queue, "parent_endpoint", lambda *a: (teacher, sha, {}, {}))
    order = []
    monkeypatch.setattr(
        queue, "run_stage", lambda cfg, name, parent, pending: order.append((name, parent))
    )
    waiting = threading.Event()
    monkeypatch.setattr(queue, "status", lambda state, **kw: waiting.set())
    with (tmp_path / "queue.lock").open("a") as original:
        fcntl.flock(original, fcntl.LOCK_EX)
        listener = threading.Thread(target=queue.supervise, daemon=True)
        listener.start()
        assert waiting.wait(3)
        assert order == []
        with pytest.raises(BlockingIOError):
            queue.supervise()
    listener.join(3)
    assert not listener.is_alive()
    assert order == [(key, teacher) for key in ("student", *cfg["followups"])]
    names = set()
    for i, stage in enumerate(cfg["followups"]):
        plan = stage_plan(cfg, stage)
        assert plan["steps"] == 12000 and plan["batch"] == 24
        assert plan["seed"] == 20261223
        assert schedule(plan, 12000) == (320, plan["lr_floor"])
        assert [plan[k] for k in ("structured_noise", "ring_loss", "joint_bound")] == [
            i > 0,
            i > 1,
            i > 2,
        ]
        names.add(plan["run_name"])
    assert len(names) == 4
    monkeypatch.setattr(queue, "parent_endpoint", lambda *a: (teacher, "wrong", {}, {}))
    with pytest.raises(ValueError, match="pinned"):
        queue.main()


def test_resume_same_boundary_after_pause_and_skip_published_review(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    plan = stage_plan(cfg, "compact")
    parent = tmp_path / "parent"
    parent.write_bytes(b"teacher")
    ck = tmp_path / "student.safetensors"
    ck.write_bytes(b"ema")
    sha = queue.digest(ck)
    recipe = {**plan, "parent_ema_sha256": queue.digest(parent)}
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue, "FOLLOWUPS", True)
    monkeypatch.setattr(queue, "parent_endpoint", lambda *a: (ck, sha, recipe, {}))
    boundaries = []
    previews = []
    timings = []
    pause = tmp_path / "selective.pause"

    def fake_train(stage, plan, boundary):
        boundaries.append(boundary)
        if len(boundaries) == 1:
            pause.touch()
            raise subprocess.CalledProcessError(75, "optimizer")
        return ck

    monkeypatch.setattr(queue, "train", fake_train)
    monkeypatch.setattr(queue.time, "sleep", lambda _: pause.unlink())
    monkeypatch.setattr(queue, "preview", previews.append)
    monkeypatch.setattr(queue, "timing", lambda ck, narrow: timings.append(narrow))
    monkeypatch.setattr(queue, "review", lambda *a: pytest.fail("rewrote existing review"))
    report = tmp_path / "report.md"
    report.write_text("reviewed")
    queue.publish(
        tmp_path / "native-student-review.json", {"checkpoint": sha, "report": str(report)}
    )
    assert queue.run_stage(cfg, "compact", parent, []) == ck
    assert boundaries == [100, 100, 3000, 6000, 12000]
    assert len(previews) == 3 and timings == [True]
    assert not pause.exists()


def test_paired_preview_reuses_verified_boundaries_before_full_review(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    plan = stage_plan(cfg, "innovation")
    parent = queue.CONFIG
    recipe = {**plan, "parent_ema_sha256": queue.digest(parent)}
    monkeypatch.setattr(bakeoff, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    events = []

    def train(stage, plan, step):
        ck = queue.verified_endpoint(plan["run_name"], step)
        if ck:
            return ck
        events.append(step)
        stem = plan["run_name"]
        ck = tmp_path / stem / f"{stem}-{step:06d}.safetensors"
        ck.parent.mkdir(exist_ok=True)
        ck.write_bytes(str(step).encode())
        queue.publish(ck.with_suffix(".json"), {"step": step, "sha256": queue.digest(ck)})
        return ck

    def preview(cmd, log):
        events.append("preview")
        cmd[2].parent.mkdir(exist_ok=True)
        queue.publish(
            cmd[2], {"checkpoint": {"loaded_sha256": queue.digest(cmd[1])}, "summary": {}}
        )

    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "run", preview)
    monkeypatch.setattr(queue, "parent_endpoint", lambda *args: (None, "", recipe, {}))
    monkeypatch.setattr(queue, "review", lambda *args: events.append("review"))
    monkeypatch.setattr(queue, "timing", lambda *args, **kwargs: events.append("timing"))
    args = (cfg, "innovation", parent, [])
    queue.run_stage(*args, through_first_snapshot=True)
    assert events == [100, "preview", 3000, "preview"]
    events.clear()
    queue.run_stage(*args)
    assert events == [6000, "preview", 12000, "review", "timing"]


def test_narrow_benchmark_is_an_additional_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    ck = tmp_path / "student.safetensors"
    ck.write_bytes(b"ema")
    sha = queue.digest(ck)
    out = Path("docs/results/native-student")
    out.mkdir(parents=True)
    exports = []

    def fake_run(cmd, log, **kwargs):
        if cmd[0].endswith("benchmark_native_engine.py"):
            key = cmd[2].name.removesuffix("-engine.json")
            assert ("--narrow-overlap" in cmd) == (key == "local32")
            assert cmd[cmd.index("--size") + 1] == (384 if key.startswith("local") else 1024)
            queue.publish(
                cmd[2], {"checkpoint_sha256": sha, "overlap": 32 if key == "local32" else 64}
            )
        elif cmd[0].endswith("time_native_raw_export.py"):
            key = cmd[2].name.split("-")[0]
            scene = cmd[cmd.index("--scene") + 1]
            assert ("--narrow-overlap" in cmd) == (key == "local32")
            assert ("--local-pass" in cmd) == key.startswith("local")
            exports.append((key, scene))
            queue.publish(
                cmd[2],
                {
                    "checkpoint": sha,
                    "scene": scene,
                    "exports": [1],
                    "benchmark_sha256": queue.digest(out / (key + "-engine.json")),
                },
            )
        else:
            assert cmd[0].endswith("audit_native_context.py") and "--narrow-overlap" in cmd
            queue.publish(
                cmd[2], {"checkpoint": sha, "rows": list(dict.fromkeys(k for k, _ in exports))}
            )

    monkeypatch.setattr(queue, "run", fake_run)
    queue.timing(ck, narrow=True)
    queue.timing(ck, narrow=True)
    assert exports == [
        (key, scene)
        for key in ("bounded", "single", "local", "local32")
        for scene in ("cab", "platform")
    ]


def test_graph_reuses_matched_local32_exports_and_checks_each_scene(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ck = tmp_path / "student.safetensors"
    out = Path("docs/results/native-student")
    out.mkdir(parents=True)
    engine = out / "local32-engine.json"
    engine.write_bytes(b"engine")
    calls = []

    def receipt(scene, graph):
        row = {"mode": "unified", "receipt": {"cuda_tile_graphs": int(graph)}, "tiff_sha256": scene}
        return {
            "scene": scene,
            "source_sha256": scene,
            "checkpoint": "ema",
            "benchmark_sha256": queue.digest(engine),
            "exports": [row, row],
            "status": "completed paired full-frame exports",
        }

    def fake(cmd, log):
        scene = cmd[cmd.index("--scene") + 1]
        assert {"--local-pass", "--narrow-overlap", "--native-optical-graph"} <= set(cmd)
        calls.append(scene)
        queue.publish(cmd[2], receipt(scene, True))

    monkeypatch.setattr(queue, "run", fake)
    for scene in ("cab", "platform"):
        queue.publish(out / f"local32-{scene}.json", receipt(scene, False))
    queue.time_optical_graph(ck, "ema")
    queue.time_optical_graph(ck, "ema")
    assert calls == ["cab", "platform"]
    graph = out / "local32-graph-platform.json"
    for field in ("source_sha256", "benchmark_sha256", "checkpoint"):
        queue.publish(graph, {**receipt("platform", True), field: "different"})
        with pytest.raises(ValueError, match="optical replay"):
            queue.time_optical_graph(ck, "ema")


def test_student_recovery_binds_original_optimizer_and_new_source(tmp_path, monkeypatch):
    import json

    import torch
    import train_nafnet_detail as trainer

    original = {"source_commit": "old", "training_source_manifest": "a", "seed": 9}
    current = {**original, "source_commit": "new", "training_source_manifest": "b"}
    recipe = tmp_path / "recipe.json"
    impl = {"manifest": "b"}
    assert trainer.bind_student_sampling(tmp_path, current, impl)["optical_sampling"]
    queue.publish(recipe, original)
    sha = queue.digest(recipe)
    monkeypatch.setattr(trainer, "STUDENT_RECIPE", sha)
    state = tmp_path / "resume.pt"
    torch.save({"step": 72000, "recipe": sha}, state)
    with pytest.raises(ValueError, match="optimizer changed"):
        trainer.bind_student_sampling(tmp_path, current, impl)
    monkeypatch.setattr(trainer, "STUDENT_STATE", queue.digest(state))
    with pytest.raises(ValueError, match="recipe changed"):
        trainer.bind_student_sampling(tmp_path, {**current, "seed": 10}, impl)
    assert trainer.bind_student_sampling(tmp_path, current, impl) == original
    assert impl["recovery"]["source_commit"] == "new"
    assert queue.digest(recipe) == sha
    (tmp_path / "segments.jsonl").write_text(json.dumps({"implementation": impl}) + "\n")
    torch.save({"step": 72500, "recipe": sha}, state)
    assert trainer.bind_student_sampling(tmp_path, current, {"manifest": "b"}) == original
    with pytest.raises(ValueError, match="implementation changed"):
        trainer.bind_student_sampling(tmp_path, current, {"manifest": "c"})
