import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nafnet_detail_data as data
import nafnet_selection as selection
import run_nafnet_detail as queue
import run_nafnet_reconstruction as follow
import run_nafnet_refinement as probes
from benchmark_nafnet_pilot import batch
from nafnet_continuation_data import read
from nafnet_refinement import WideMean, flat_highpass
from native_fp8 import fp8_tactics, insert_qdq
from train_nafnet_detail import supervised_extra

from demosaic.naf_engine import narrow_directory, native_precision_ok
from demosaic.unified_gat import signed_gat


def test_flat_loss_scopes_and_rgb():
    cfg = read(queue.CONFIG)
    b = batch("flat", 64, "cpu")
    plan = data.stage_plan(cfg, "flat28")
    control = data.stage_plan(cfg, "noise28")
    assert plan == {**control, "run_name": "nafnet-flat28", "flat_highpass_weight": 0.03}

    def cost(rgb):
        z = signed_gat(rgb, b["shot"], b["read"]).requires_grad_()
        loss = supervised_extra(z, b, plan)
        assert supervised_extra(z, b, control) == 0
        loss.backward()
        assert z.grad.isfinite().all()
        return loss.item()

    clean = b["target"]
    assert cost(clean) < 1e-5
    assert cost(clean + 0.0005) < 1e-5
    for ch in range(3):
        noisy = clean.clone()
        noisy[:, ch, ::2, :] += 0.001
        assert cost(noisy) > 0.01
    other = {**b, "domain": "photo"}
    assert supervised_extra(clean, other, plan) == 0
    with pytest.raises(ValueError):
        flat_highpass(clean, other)


def test_encoder30_and_combined_selection(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    base = data.stage_plan(cfg, "general28")
    plan = data.stage_plan(cfg, "encoder30")
    assert list(map(len, plan["student_blocks"])) == [2, 2, 4, 8, 6, 2, 2, 2, 2]
    assert plan["student_blocks"][4] == [0, 1, 2, 9, 10, 11]
    assert {k for k, v in base.items() if plan[k] != v} == {"student_blocks", "run_name"}
    monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "dec26").mkdir()
    path = tmp_path / "dec26/synthesis-decision.json"
    factors = ["gentle28", "encoder30", "flat28", "pairs28", "profile28", "anchor28"]
    queue.publish(path, {"run": True, "teacher": base["teacher_sha256"], "factors": factors})
    choice = data.stage_plan(cfg, "synthesis")
    assert choice["selection_sha256"] == queue.digest(path)
    assert choice["lr_peak"] == 3e-5 and choice["student_blocks"] == plan["student_blocks"]
    assert choice["balanced_repeat_fraction"] == 0.5 and choice["flat_highpass_weight"] > 0
    assert choice["normal_profile_weight"] > 0 and choice["paired_detail_weight"] > 0
    assert choice["photo_teacher_floor"] == 0.5
    assert data.stage_plan(cfg, "general28") == base
    for invalid in (
        ["anchor28"],
        ["noise28", "flat28"],
        ["encoder30", "encoder30"],
        ["gentle28", "four"],
    ):
        with pytest.raises(ValueError):
            data.synthesis_plan(cfg, invalid)


def test_selector_rejects_wrong_tradeoffs():
    ref = dict.fromkeys(
        (
            "photo",
            "ordinary",
            "known",
            "unseen",
            "iso12800",
            "shadows",
            "left",
            "mesh",
            "leakage",
            "green",
            "chroma",
            "repeat",
            "peak",
            "width",
            "spread",
        ),
        1.0,
    )
    rows = {
        k: ref.copy()
        for k in (
            "general28",
            "gentle28",
            "encoder30",
            "anchor28",
            "pairs28",
            "noise28",
            "profile28",
            "flat28",
        )
    }
    assert selection.choose(rows) == []
    for name in ("gentle28", "anchor28", "encoder30"):
        rows[name].update(photo=2, ordinary=2)
    rows["gentle28"]["shadows"] = 0
    rows["pairs28"].update(left=2, mesh=2, leakage=2)
    rows["profile28"].update(peak=0.5, width=4)
    for name in ("noise28", "flat28"):
        rows[name].update(shadows=2, iso12800=2, repeat=2)
    assert selection.choose(rows) == ["encoder30", "anchor28", "noise28"]
    rows["gentle28"]["shadows"] = 1
    rows["pairs28"]["leakage"] = 1
    rows["profile28"]["width"] = 2.8
    rows["flat28"].update(green=0.5, chroma=0.6)
    assert selection.choose(rows) == [
        "gentle28",
        "encoder30",
        "anchor28",
        "pairs28",
        "flat28",
        "profile28",
    ]


def test_wide_pool_keeps_stride_and_dc():
    for s in (2, 4, 8, 16, 32):
        v = torch.ones(1, 3, 6 * s, 8 * s)
        torch.testing.assert_close(WideMean(s)(v), torch.ones(1, 3, 6, 8))


def test_fp8_requires_compute_and_separate_policy():
    assert narrow_directory(384, deep_fp8=True) != narrow_directory(384)
    with pytest.raises(ValueError):
        narrow_directory(448, deep_fp8=True)
    plain = {"rows": [{"input_std": s, "engine": {"rms": 0.0004}} for s in (0.01, 0.25, 0.6)]}
    assert native_precision_ok(plain)
    assert not native_precision_ok(plain, fp8_benchmark=True)
    plain["rows"][-1]["engine"]["rms"] = 0.004
    assert not native_precision_ok(plain)
    fp8 = {**plain, "deep_fp8": {}}
    assert not native_precision_ok(fp8)
    assert native_precision_ok(fp8, fp8_benchmark=True)
    fp8["rows"][0]["engine"]["rms"] = 0.002
    assert not native_precision_ok(fp8, fp8_benchmark=True)
    layers = [
        {"Name": "copy", "LayerType": "Reformat", "Inputs": ["FP8"]},
        {"Name": "fp16", "LayerType": "Convolution", "Inputs": ["FP16"], "Outputs": ["FP8"]},
    ]
    assert not fp8_tactics(layers)
    layers.append(
        {"Name": "deep", "LayerType": "correlation", "TacticName": "sm89_xmma_gemm_e4m3f16"}
    )
    assert [v["name"] for v in fp8_tactics(layers)] == ["deep"]


def test_explicit_qdq_only_on_matched_pointwise_inputs():
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    x, y = [
        h.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1, 2, 8, 8])
        for name in ("x", "y")
    ]
    w = onnx.numpy_helper.from_array(np.ones((2, 2, 1, 1), np.float16), "block.weight")
    layer = h.make_node("Conv", ["x", w.name], ["y"])
    model = h.make_model(
        h.make_graph([layer], "probe", [x], [y], [w]), opset_imports=[h.make_opsetid("", 18)]
    )
    result, scales = insert_qdq(model, {"backbone.block": 2.0})
    assert result.opset_import[0].version == 19
    assert [n.op_type for n in result.graph.node] == ["QuantizeLinear", "DequantizeLinear"] * 2 + [
        "Conv"
    ]
    assert scales["backbone.block"]["input"] == 2 * scales["backbone.block"]["weight"]
    assert (
        next(t for t in result.graph.initializer if t.name == "e4m3_zero").data_type
        == onnx.TensorProto.FLOAT8E4M3FN
    )
    with pytest.raises(ValueError):
        insert_qdq(model, {"backbone.absent": 1.0})


def test_same_layout_cli_budget_and_source(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, "OUT", tmp_path)
    ck = tmp_path / "encoder30.safetensors"
    registry = read(Path("configs/fixed-qualitative.json"))

    def save(size, scene, wall):
        out = tmp_path / ck.stem / f"tile-{size}"
        out.mkdir(parents=True, exist_ok=True)
        engine = out / "engine.json"
        queue.publish(engine, {"checkpoint_sha256": "a", "size": size, "overlap": 32})
        raw = registry["sources"][registry["scenes"][scene]["input"]]
        row = {
            "mode": "unified",
            "checkpoint": "a",
            "tiff_sha256": "rgb",
            "receipt": {"cuda_tile_graphs": 1},
            "wall_seconds": wall,
            "end_to_end_seconds": 22,
        }
        path = out / f"{scene}-graph.json"
        queue.publish(
            path,
            {
                "checkpoint": "a",
                "scene": scene,
                "source_sha256": raw["sha256"],
                "benchmark_sha256": queue.digest(engine),
                "status": "completed paired full-frame exports",
                "exports": [row, row],
            },
        )
        return path

    assert not probes.speed_decision(ck, "a")["run"]
    save(384, "cab", 29)
    save(384, "platform", 31)
    save(448, "cab", 31)
    save(448, "platform", 29)
    assert not probes.speed_decision(ck, "a")["run"]
    path = save(448, "cab", 30)
    assert probes.speed_decision(ck, "a")["eligible"] == ["448"]
    queue.publish(path, {**read(path), "source_sha256": "bad"})
    with pytest.raises(ValueError):
        probes.speed_decision(ck, "a")


def test_flat_decision_uses_both_channels_and_verifies_scores(tmp_path, monkeypatch):
    ck = tmp_path / "noise.safetensors"
    ck.write_bytes(b"ema")
    monkeypatch.setattr(probes, "RESULTS", tmp_path)
    out = tmp_path / queue.label(ck)
    out.mkdir()

    def scores(g, c):
        return {"green_highpass_rms_dn16": g, "chroma_highpass_rms_dn16": c}

    values = {"Quality": scores(4, 3), "noise": scores(3, 3)}

    def save():
        queue.publish(
            out / "flat-nulls.json",
            {
                "checkpoints": {
                    "Quality": probes.MODES["quality"].sha256,
                    "noise": queue.digest(ck),
                },
                "source_sha256": queue.digest("scripts/audit_spectral_nulls.py"),
                "precision": "CUDA IEEE FP32",
                "count": 96,
                "draws_per_surface": 2,
                "rows": [{"models": values}] * 96,
                "summary": {
                    name: {"all": {k: {"mean": v} for k, v in vs.items()}}
                    for name, vs in values.items()
                },
            },
        )

    save()
    assert not probes.flat_decision(ck)["run"]
    values["noise"] = scores(3, 3.2)
    save()
    assert probes.flat_decision(ck)["run"]
    ck.write_bytes(b"another")
    with pytest.raises(ValueError):
        probes.flat_decision(ck)


def test_all_conditional_jobs_run_and_pair(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    monkeypatch.setattr(queue, "REFINEMENT", True)
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(probes, "OUT", tmp_path)
    monkeypatch.setattr(follow, "verified_teacher", lambda cfg: "teacher")
    monkeypatch.setattr(follow, "parent_endpoint", lambda d, s: (d.name,))
    monkeypatch.setattr(follow, "check_gradients", lambda *args: None)
    monkeypatch.setattr(probes, "diagnostics", lambda *args: {"run": True})
    monkeypatch.setattr(probes, "pool_replay", lambda ck: None)
    replayed = []
    monkeypatch.setattr(probes, "replay_trained", lambda ck, *args: replayed.append(ck))
    monkeypatch.setattr(probes, "flat_decision", lambda ck: {"run": ck == "noise28"})
    monkeypatch.setattr(
        selection,
        "select_combination",
        lambda f, *args: {
            "run": "encoder30" in f and "flat28" in f,
            "factors": ["encoder30", "flat28"],
        },
    )
    ran = []
    paired = []
    monkeypatch.setattr(queue, "run_stage", lambda cfg, stage, *args: ran.append(stage) or stage)
    monkeypatch.setattr(probes, "paired_curve", lambda cs, out: paired.append(cs))
    follow.execute(cfg)
    assert ran == cfg["refinement_trials"] + cfg["conditional_trials"]
    assert replayed == ["encoder30", "synthesis"]
    assert ["noise28", "flat28"] in paired
    assert not read(tmp_path / "refinement-status.json")["skipped"]
