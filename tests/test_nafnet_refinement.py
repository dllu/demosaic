import fcntl
import sys
import threading
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nafnet_selection
import run_nafnet_detail as queue
import run_nafnet_reconstruction as follow
import run_nafnet_refinement as probes
from benchmark_nafnet_pilot import batch
from nafnet_continuation_data import read
from nafnet_detail_data import stage_plan
from nafnet_refinement import normal_profiles, optical_tail, repeat_groups, repeat_powers
from train_nafnet_detail import supervised_extra, teacher_weight

from demosaic.directional_nafnet import DirectionalNAFNet
from demosaic.inference import positions
from demosaic.naf_engine import NativePatchEngines, narrow_directory
from demosaic.read_likelihood import ReadLikelihood
from demosaic.tile_graph import NativeOpticalReplay
from demosaic.unified_gat import signed_gat


def test_only_one_change_per_general28_trial():
    cfg = read(queue.CONFIG)
    control = stage_plan(cfg, "general28")
    for stage in cfg["refinement_trials"]:
        delta = cfg[stage].copy()
        assert delta.pop("base") == "general28"
        assert len(delta) == 2
        assert stage_plan(cfg, stage) == {**control, **delta}
    anchor = stage_plan(cfg, "anchor28")
    for step in (100, 4000, 5000, 6000, 7000, 8000, 12000):
        assert teacher_weight(anchor, step, True, "photo") == 0
        for domain in ("repeat", "strand", "native", "flat", "paired", "pixelshift"):
            assert teacher_weight(anchor, step, False, domain) == teacher_weight(
                control, step, False
            )
        assert teacher_weight(anchor, step, False, "photo") == max(
            0.5, teacher_weight(control, step, False)
        )


def test_pairs_couple_only_corresponding_reads_and_share_adc():
    b = batch("fine", 64, "cpu", paired_detail=True)
    assert b["domain"] == "strand" and not b.get("optical_pair")
    for key in ("colors", "saturation_cutoff", "shot", "read", "matrix", "wb"):
        assert b[key].equal(b[key][:1].expand_as(b[key]))
    assert b["raw"].equal(batch("fine", 64, "cpu", paired_detail=True)["raw"])
    for i in (0, 2):
        assert torch.equal(b["target"][i], b["target"][i + 1])
        assert not torch.equal(b["raw"][i], b["raw"][i + 1])
    a, c = b["detector_expectation"].chunk(2)
    left, right = b["raw"].chunk(2)
    assert (a == c).float().mean() > 0.5 and (a != c).any()
    assert left[a == c].equal(right[a == c])
    z = signed_gat(b["target"], b["shot"], b["read"])
    plan = stage_plan(read(queue.CONFIG), "pairs28")
    assert supervised_extra(z, b, plan) < 1e-7
    # Collapsing one state loses real structure even with no repeat noise.
    assert supervised_extra(z[:2].repeat(2, 1, 1, 1), b, plan) > 0
    offsets = torch.tensor([-1, 1, -1, 1])[:, None, None, None] * 0.01
    v = (z + offsets).requires_grad_()
    risk = repeat_groups(v, b)
    risk.backward()
    assert risk > 0 and v.grad.isfinite().all() and v.grad.abs().sum() > 0


def test_repeat_powers_keep_dark_area_bias_and_variance_separate():
    clean = torch.full((1, 3, 64, 96), 0.002)
    clean[..., 32:64] = 0.02
    clean[..., 64:] = 0.2
    offsets = torch.tensor([-1.0, 1.0] * 3)[:, None, None, None] * 0.001
    raw = clean + offsets
    powers = repeat_powers(raw, clean, 0.001, 3e-6)
    assert powers.shape == (6, 4)
    assert (powers[:, 0] > 0).all() and powers[:, 0].sum() == 40 * 72
    torch.testing.assert_close(powers[:, 1] + powers[:, 2], powers[:, 3])
    assert (powers[:, 2] < 0).all()  # finite-sample correction stays signed
    biased = repeat_powers((clean + 0.002).expand_as(raw), clean, 0.001, 3e-6)
    assert (biased[:, 2] > 0).all() and (biased[:, 1] == 0).all()
    b = batch("repeat", 48, "cpu")
    z = signed_gat(b["target"], b["shot"], b["read"])
    assert repeat_groups(z, b) < 1e-7
    assert repeat_groups(z + 0.01, b) > 0


def test_normal_profiles_penalize_blur_displacement_and_bright_rim():
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    target = (0.01 + 0.5 * (x + y > 63)).expand(2, 3, -1, -1)
    shot, read_noise = torch.full((2,), 0.0001), torch.full((2,), 1e-7)
    assert normal_profiles(target, target, shot, read_noise) == 0
    for pred in (target.roll(1, -1), torch.nn.functional.avg_pool2d(target, 3, 1, 1)):
        assert normal_profiles(pred, target, shot, read_noise) > 0
    rim = target.clone()
    rim[:, 0, x + y == 66] += 0.1
    b = {"target": target, "shot": shot, "read": read_noise, "shared_psf": True}
    z = signed_gat(rim, shot, read_noise).requires_grad_()
    proposal = z.detach().clone().requires_grad_()
    cost = optical_tail(z, {"proposal": proposal}, b)
    cost.backward()
    for image in (z, proposal):
        assert image.grad.isfinite().all() and image.grad[1, 0].abs().sum() > 0
        assert not image.grad[0].any()
    with pytest.raises(ValueError):
        optical_tail(z, {"proposal": z}, {**b, "shared_psf": False})


def test_optical_gain_retains_guidance_and_does_not_change_blind_inference():
    model = DirectionalNAFNet(ReadLikelihood(0.00075, 3.0))
    model.set_radiometry([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    model.set_electron_anchors([[1.0e-5, 2.0e-9], [0.0035, 1.9e-5]])
    model.set_noise(0.00045, 4e-7)
    b = batch("optical", 48, "cpu")
    args = (b["raw"][:1], None, b["colors"][:1], b["wb"][:1], b["matrix"][:1])
    with torch.no_grad():
        model.directional_head[-1].bias.fill_(0.5)
        blind = model(*args)
        offsets = torch.full_like(b["field"][:1], 0.2)

        def proposal():
            return model(
                *args,
                lens_offsets=offsets,
                blur_sigma=[0.4] * 3,
                return_gat=True,
                return_stages=True,
            )[1]

        full = proposal()
        model.directional_gain = 0
        zero = proposal()
        assert torch.equal(blind, model(*args))
        assert not torch.equal(zero["proposal"], zero["optical"])
        assert not torch.equal(zero["proposal"], full["proposal"])
        model.directional_gain = 0.5
        torch.testing.assert_close(
            proposal()["proposal"], (full["proposal"] + zero["proposal"]) / 2
        )


def test_local_tile_sizes_are_separate_and_validate_actual_plan():
    assert narrow_directory(384) == "local-pass-32"
    assert len({narrow_directory(n) for n in (384, 416, 448)}) == 3
    with pytest.raises(ValueError):
        narrow_directory(512)
    model = DirectionalNAFNet(ReadLikelihood(0.00075, 3.0))
    model.set_noise(0.00045, 4e-7)
    for size, count in ((384, 850), (416, 713), (448, 588)):
        x, y = [len(positions(v, size, size - 32)) for v in (11680, 8768)]
        assert x * y == count
        model.neural_engine = NativePatchEngines({(size, size): object()}, "cpu")
        replay = NativeOpticalReplay(model)
        assert replay.size == size
        with pytest.raises(ValueError, match="optical tile"):
            replay(torch.empty(1, 4, 32, 32), None, None, None, None, lens_offsets=torch.empty(1))
    model.neural_engine = NativePatchEngines({(448, 416): object()}, "cpu")
    with pytest.raises(ValueError):
        NativeOpticalReplay(model)


def test_refinement_waits_for_priority_and_probes_before_optimizing(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    stages = ["anchor28", "pairs28", "noise28", "profile28"]
    planned = stages + ["encoder30", "flat28", "synthesis"]
    assert follow.stages(cfg, "refinement") == planned
    for name in planned:
        f = tmp_path / (name + "-native-source")
        f.mkdir()
        (f / "configs").symlink_to(Path("configs").resolve())
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue, "REFINEMENT", True)
    monkeypatch.setattr(queue, "RECONSTRUCTION", False)
    monkeypatch.setattr(queue, "FOLLOWUPS", False)
    assert follow.group()[1:3] == ("priority", "General4")
    waiting = threading.Event()
    events = []
    monkeypatch.setattr(queue, "status", lambda *a, **kw: waiting.set())
    monkeypatch.setattr(follow, "verified_teacher", lambda cfg: "teacher")
    monkeypatch.setattr(follow, "parent_endpoint", lambda *a: ("control", None, None, None))
    monkeypatch.setattr(probes, "OUT", tmp_path)
    monkeypatch.setattr(
        probes, "diagnostics", lambda *a: events.append("diagnostics") or {"run": False}
    )
    monkeypatch.setattr(probes, "pool_replay", lambda ck: events.append("pool " + ck))
    monkeypatch.setattr(probes, "flat_decision", lambda ck: {"run": False})
    monkeypatch.setattr(nafnet_selection, "select_combination", lambda *a: {"run": False})
    monkeypatch.setattr(follow, "check_gradients", lambda p, s, t: events.append("probe " + s))
    monkeypatch.setattr(queue, "run_stage", lambda c, s, t, p: events.append((s, t)) or s)
    monkeypatch.setattr(probes, "paired_curve", lambda c, p: events.append(tuple(c)))

    def restart(seconds):
        assert not events
        queue.publish(tmp_path / "priority-status.json", {"state": follow.DONE})

    monkeypatch.setattr(follow.time, "sleep", restart)
    with (tmp_path / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        worker = threading.Thread(target=follow.supervise, daemon=True)
        worker.start()
        assert waiting.wait(3)
        assert not events
        with pytest.raises(BlockingIOError):
            follow.supervise()
    worker.join(3)
    assert not worker.is_alive()
    assert events == [
        "diagnostics",
        *[v for s in stages[:2] for v in ("probe " + s, (s, "teacher"), ("control", s))],
        "pool pairs28",
        *[v for s in stages[2:] for v in ("probe " + s, (s, "teacher"), ("control", s))],
    ]


def test_intermediate_panel_reuses_only_matching_receipt(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    plan = stage_plan(cfg, "general28")
    ck = tmp_path / "general28-006000.safetensors"
    ck.write_bytes(b"ema")
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(probes, "verified_endpoint", lambda *a: ck)
    teacher = queue.CONFIG
    recipe = ck.parent / "recipe.json"
    queue.publish(recipe, {**plan, "parent_ema_sha256": queue.digest(teacher)})
    record = {
        "complete": False,
        "sha256": queue.digest(ck),
        "examples": 6000 * plan["batch"],
        "recipe": queue.digest(recipe),
    }
    queue.publish(ck.with_suffix(".json"), record)
    calls = []

    def review(path, parent, step):
        calls.append((path, parent, step))
        queue.publish(
            tmp_path / (queue.label(ck) + "-review.json"),
            {"report": str(recipe), "checkpoint": record["sha256"]},
        )

    monkeypatch.setattr(queue, "review", review)
    for _ in range(2):
        assert probes.intermediate(cfg, "general28", 6000, teacher) == ck
    assert calls == [(ck, teacher, 6000)]
    queue.publish(recipe, {**plan, "parent_ema_sha256": "other"})
    with pytest.raises(ValueError):
        probes.intermediate(cfg, "general28", 6000, teacher)


def test_geometries_bind_both_graph_paths_and_all_crops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(probes, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(probes, "deployment_detail", lambda *args: None)
    ck = tmp_path / "model.safetensors"
    ck.write_bytes(b"model")
    sha = queue.digest(ck)
    seen = []
    receipts = {}

    def fake(cmd, log, **kwargs):
        seen.append(cmd[0])

        def arg(flag):
            return cmd[cmd.index(flag) + 1]

        size = (
            arg("--size")
            if "--size" in cmd
            else arg("--local-size")
            if "--local-size" in cmd
            else None
        )
        fp8 = "--deep-fp8" in cmd
        if size:
            engine = (
                tmp_path / "trt" / sha / narrow_directory(size, deep_fp8=fp8) / "benchmark.json"
            )
        if cmd[0].endswith("benchmark_native_engine.py"):
            assert "--narrow-overlap" in cmd and "--single-pass" in cmd
            engine.parent.mkdir(parents=True)
            record = {"checkpoint_sha256": sha, "size": size, "overlap": 32}
            if fp8:
                inspector = cmd[2].with_suffix(".inspector.json")
                inspector.write_text("fp8 tactics")
                record["deep_fp8"] = {
                    "fp8_compute": ["gemm"],
                    "inspector_sha256": queue.digest(inspector),
                }
            for path in (engine, cmd[2]):
                queue.publish(path, record)
        elif cmd[0].endswith("time_native_raw_export.py"):
            assert "--local-pass" in cmd and "--narrow-overlap" in cmd
            row = {
                "mode": "unified",
                "tiff_sha256": str(size),
                "receipt": {"cuda_tile_graphs": int("--native-optical-graph" in cmd)},
            }
            queue.publish(
                cmd[2],
                {
                    "checkpoint": sha,
                    "scene": arg("--scene"),
                    "benchmark_sha256": queue.digest(engine),
                    "status": "completed paired full-frame exports",
                    "exports": [row, row],
                    "source_sha256": "raw",
                },
            )
        elif cmd[0].endswith("audit_native_context.py"):
            queue.publish(
                cmd[2], {"checkpoint": sha, "rows": {"local32": {"engine": queue.digest(engine)}}}
            )
        elif cmd[0].endswith("fixed_qualitative.py"):
            path = Path(".cache/fixed-qualitative/runs") / arg("--label") / "receipt.json"
            path.parent.mkdir(parents=True)
            queue.publish(
                path,
                {
                    "checkpoint_sha256": sha,
                    "research_fp8": fp8,
                    "cases": list(range(37)),
                    "unified_neural_engine": {
                        "sha256": queue.digest(arg("--unified-engine-dir") / "benchmark.json")
                    },
                },
            )
            receipts[arg("--label")] = queue.digest(path)
        else:
            if cmd[2].endswith("-e4m3"):
                assert "--compare-grids" not in cmd and cmd[2] == cmd[1] + "-e4m3"
            else:
                assert "--compare-grids" in cmd
            queue.publish(
                cmd[3],
                {
                    "eager_receipt_sha256": receipts[cmd[1]],
                    "compiled_receipt_sha256": receipts[cmd[2]],
                },
            )

    for module in (probes, queue):
        monkeypatch.setattr(module, "run", fake)
    for size in (384, 448):
        probes.geometry(ck, size)
    assert seen.count("scripts/time_native_raw_export.py") == 8
    probes.geometry(ck, 384, True)
    assert seen.count("scripts/time_native_raw_export.py") == 12
    seen.clear()
    probes.geometry(ck, 448)
    probes.geometry(ck, 384, True)
    assert not seen
    inspector = probes.OUT / ck.stem / "tile-384-e4m3" / "engine.inspector.json"
    inspector.write_text("changed")
    with pytest.raises(ValueError, match="FP8"):
        probes.geometry(ck, 384, True)
    path = probes.OUT / ck.stem / "tile-448" / "cab-graph.json"
    data = read(path)
    data["exports"][0]["tiff_sha256"] = "bad"
    queue.publish(path, data)
    with pytest.raises(ValueError, match="RGB16"):
        probes.geometry(ck, 448)
