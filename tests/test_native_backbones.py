import json
import os
import subprocess
import sys
import time
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from backbone_training_data import VerifiedPhotos, digest
from bind_native_backbone_endpoint import publish
from run_native_bakeoff import wait_for_optimizer
from torch import nn

from demosaic.backbones.native_warm import configure
from demosaic.backbones.restormer import RelativePosition
from demosaic.bayer_geometry import rectified_phases
from demosaic.cfa import malvar, mosaic
from demosaic.naf_engine import load_native_patch_engines, native_trunk_sources
from demosaic.unified_backbone import DONORS, NativeSensorBackbone
from demosaic.unified_gat import signed_gat


def test_repeated_review_preserves_receipt_hash(tmp_path):
    path = tmp_path / "checkpoint.json"
    publish(path, {"metadata": {"weights": "EMA", "backbone": "nafx"}})
    original = path.read_bytes()
    publish(path, {"metadata": {"backbone": "nafx", "weights": "EMA"}})
    assert path.read_bytes() == original
    publish(path, {"metadata": {"weights": "EMA", "backbone": "nafnet"}})
    assert json.loads(path.read_text())["metadata"]["backbone"] == "nafnet"


def test_paused_learner_keeps_its_reviews_without_blocking_the_active_budget(tmp_path, monkeypatch):
    import run_native_bakeoff as runner

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/native-bakeoff-schedule.json").write_text('{"active_runs":["leader"]}')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(
        runner, "RUNS", {"leader": ("nafnet", 1, 50, ()), "paused": ("nafx", 1, 150, ())}
    )
    monkeypatch.setattr(runner, "progress", lambda _: {"step": 50, "active_seconds": 10})
    queued = []
    runner.train_all(lambda name, step: queued.append((name, step)))
    assert queued == [("leader", 50), ("paused", 50)]


def test_stalled_checkpoint_yields_without_losing_committed_state(tmp_path):
    (tmp_path / "resume.pt").write_bytes(b"complete")
    program = """
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open('resume.pt.tmp', 'wb', buffering=0) as output:
    output.write(b'partial')
    time.sleep(20)
"""
    started = time.time() - 60
    with subprocess.Popen([sys.executable, "-c", program], cwd=tmp_path) as process:
        result = wait_for_optimizer(process, tmp_path, started, timeout=0.15, poll=0.04, grace=0.05)
    assert result["partial_bytes"] == 7
    assert result["wall_seconds"] - result["uncommitted_seconds"] >= 59
    assert (tmp_path / "resume.pt").read_bytes() == b"complete"
    assert next(tmp_path.glob("stalled-*.pt.partial")).read_bytes() == b"partial"


def test_old_partial_checkpoint_does_not_interrupt_a_new_learner(tmp_path):
    (tmp_path / "resume.pt").touch()
    (tmp_path / "resume.pt.tmp").touch()
    started = time.time()
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"]) as process:
        assert wait_for_optimizer(process, tmp_path, started, timeout=0.05, poll=0.02) is None


def test_photo_digest_reuse_across_resumes_and_same_size_edits(tmp_path):
    source = tmp_path / "photo"
    source.write_bytes(b"original")
    expected = digest(source)
    stamp = source.stat()
    database = tmp_path / "verified.sqlite3"
    with patch("backbone_training_data.digest", wraps=digest) as read:
        VerifiedPhotos(database).check(source, expected)
        reopened = VerifiedPhotos(database)
        reopened.check(source, expected)
        assert read.call_count == 1
        source.write_bytes(b"modified")
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with pytest.raises(ValueError, match="Photo changed"):
            reopened.check(source, expected)
        assert read.call_count == 2


def test_native_engine_binds_precision_weights_and_all_four_patch_shapes(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "test")
    trt = SimpleNamespace(__version__="11", Logger=SimpleNamespace(WARNING=0))
    model = SimpleNamespace(family="nafx")
    state = {"loaded_sha256": "1" * 64}
    patches = {}
    for h in (320, 384):
        for w in (320, 384):
            blob = f"{h}x{w}".encode()
            graph = sha256(blob).hexdigest()
            (tmp_path / f"nafx-{graph[:16]}-11.plan").write_bytes(blob)
            patches[blob.decode()] = {
                "graph_sha256": graph,
                "engine_sha256": sha256(blob).hexdigest(),
            }
    report = {
        "size": 1024,
        "checkpoint_sha256": state["loaded_sha256"],
        "family": "nafx",
        "donor": DONORS["nafx"],
        "device": "test",
        "trt": "11",
        "torch": str(torch.__version__),
        "trunk_sources": native_trunk_sources(),
        "patch_engines": patches,
        "rows": [{"input_std": std, "engine": {"rms": 1e-4}} for std in (0.01, 0.25, 0.6)],
    }
    report["rows"][0]["engine"]["rms"] = 0.0011
    bound = tmp_path / "benchmark.json"
    bound.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="precision"):
        load_native_patch_engines(tmp_path, model, state, {}, trt)
    report["rows"][0]["engine"]["rms"] = 0.0001
    bound.write_text(json.dumps(report))

    class Logger:
        WARNING = 0

        def __init__(self, level):
            pass

    trt.Logger = Logger
    trt.Runtime = lambda logger: object()
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr("demosaic.naf_engine.Engine", lambda *a, **kw: SimpleNamespace(tiles=1))
    policy = {}
    assert load_native_patch_engines(tmp_path, model, state, policy, trt) == digest(bound)
    assert model.neural_engine.tiles == 4 and policy["tile"] == 1024
    (tmp_path / f"nafx-{graph[:16]}-11.plan").write_bytes(b"changed")
    with pytest.raises(ValueError, match="engine changed"):
        load_native_patch_engines(tmp_path, model, state, policy, trt)


def test_separable_attention_matches_dense_relative_logits_and_gradients():
    gen = torch.Generator().manual_seed(41)
    position = RelativePosition().double()
    q, k, v = [
        torch.randn(2, 2, count, 16, dtype=torch.double, generator=gen, requires_grad=True)
        for count in (64, 144, 144)
    ]
    qry = torch.arange(64)
    key = torch.arange(144)
    ry = 11 + (key // 12)[None, :] - (qry // 8)[:, None]
    rx = 11 + (key % 12)[None, :] - (qry % 8)[:, None]
    bias = torch.einsum("bhid,ijd->bhij", q, position.rel_height[ry] + position.rel_width[rx])
    dense = torch.softmax(q @ k.transpose(-1, -2) + bias, -1) @ v
    efficient = position(q, k, v)
    torch.testing.assert_close(efficient, dense)
    dy = torch.randn(dense.shape, generator=gen, dtype=dense.dtype)
    params = (q, k, v, position.rel_height, position.rel_width)
    for observed, expected in zip(
        torch.autograd.grad(efficient, params, dy),
        torch.autograd.grad(dense, params, dy),
        strict=True,
    ):
        torch.testing.assert_close(observed, expected)


def test_composed_dark_region_is_independent_of_distant_lamp():
    # An intentionally global operation within each domain tests the outer
    # support guarantee even when every inner attention weight is nonzero.
    class Probe(nn.Module):
        sensor_residual = NativeSensorBackbone.sensor_residual

        def patch_residual(self, x):
            return x.mean((-2, -1), keepdim=True).expand_as(x)

    probe = Probe()
    dark = torch.zeros(1, 3, 1024, 1024)
    lamp = dark.clone()
    lamp[..., 60:68, 60:68] = 1
    changed = probe.sensor_residual(lamp) - probe.sensor_residual(dark)
    assert changed[..., 64, 64].min() > 0
    assert changed[..., 512:768, 512:768].count_nonzero() == 0


@pytest.mark.parametrize("family", ["restormer", "xrestormer", "nafx"])
def test_registered_adc_sites_and_odd_attention_padding(family):
    model = NativeSensorBackbone(family)
    model.set_radiometry([[0, -0.02, 0.68], [0.1, -0.1, 1.0]])
    model.set_electron_anchors([[1e-5, 2e-9], [1e-3, 2e-6]])
    model.set_noise(0.0, 0.0)
    raw = torch.rand(1, 4, 19, 23) * 0.8 + 0.03
    colors = torch.tensor([[1, 2, 0, 1]])
    with torch.no_grad():
        out = model(raw, None, colors)
    assert out.shape == (1, 3, 38, 46)
    torch.testing.assert_close(mosaic(out, colors), raw, atol=1e-5, rtol=1e-5)


def test_native_raw_stem_respects_spatial_lens_fields_and_per_image_presence():
    model = NativeSensorBackbone("nafx").eval()
    model.set_radiometry([[0, -0.02, 0.68], [0.1, -0.1, 1.0]])
    shot, read = 0.00045, 4e-7
    model.set_noise(shot, read)
    gen = torch.Generator().manual_seed(83765)
    raw = torch.rand(2, 4, 24, 32, generator=gen) * 0.6
    colors = torch.tensor([[1, 0, 2, 1], [2, 1, 1, 0]])
    y, x = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 64), indexing="ij")
    radius2 = x.square() + y.square()
    lens = torch.stack((x * radius2, y * radius2, -0.7 * x * radius2, -0.7 * y * radius2))
    lens = lens[None].expand(2, -1, -1, -1)
    present = torch.tensor([True, False])
    with torch.no_grad():
        model.backbone.output.weight.zero_()
        model.backbone.output.bias.zero_()
        got = model(raw, None, colors, lens_offsets=lens, prior_present=present, return_gat=True)
        z = signed_gat(raw, shot, read)
        direct = malvar(z, colors, torch.ones(2, 3))
        expected = malvar(
            rectified_phases(z[:1], colors[:1], lens[:1]), colors[:1], torch.ones(1, 3)
        )
    torch.testing.assert_close(got[:1], expected)
    torch.testing.assert_close(got[1:], direct[1:])
    assert (got[:1] - direct[:1]).abs().mean() > 0.001


def test_second_hybrid_blocks_start_as_identity_and_can_learn():
    from train_native_backbone import group_lr, warm_groups

    torch.manual_seed(314)
    model = NativeSensorBackbone("nafx")
    features = torch.randn(1, 32, 32, 32)
    with torch.no_grad():
        before = model.backbone(features)
    configure(model, shallow_blocks=2)
    after = model.backbone(features)
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    after.square().mean().backward()
    assert all(
        stage[i][1].beta.grad.abs().sum() > 0
        for stage in (model.backbone.enc, model.backbone.dec)
        for i in range(3)
    )
    groups = {
        g["group_name"]: {id(p) for p in g["params"]}
        for g in warm_groups(model, model.backbone.output)
    }
    assert {id(p) for p in model.backbone.output.parameters()} == groups["rgb"]
    assert id(model.backbone.enc[0][1].beta) in groups["adapter"]
    assert id(model.backbone.enc[3][0].norm1.body.weight) in groups["trunk"]
    assert sum(len(g) for g in groups.values()) == len(list(model.parameters()))
    sums = {name: sum(group_lr(name, s, 1e-4, 750) for s in range(1, 501)) for name in groups}
    assert sums["trunk"] == pytest.approx(0.0167)
    assert sums["rgb"] > 20 * sums["trunk"] and sums["adapter"] > 8 * sums["trunk"]


def test_static_export_handles_asinh_and_windows_larger_than_one_axis(tmp_path):
    onnx = pytest.importorskip("onnx")
    from export_native_trunk import prepare_static_onnx
    from onnx.reference import ReferenceEvaluator

    from demosaic.backbones.native_nafnet import LocalMean

    class Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = LocalMean(16)

        def forward(self, x):
            return self.pool(x).asinh()

    tail = Tail()
    x = torch.linspace(-32, 48, 12 * 20).view(1, 1, 12, 20)
    expected = tail(x)
    prepare_static_onnx(tail)
    graph = tmp_path / "naf-tail.onnx"
    torch.onnx.export(tail, x, graph, input_names=["features"], opset_version=18, dynamo=False)
    onnx.checker.check_model(str(graph))
    result = ReferenceEvaluator(str(graph)).run(None, {"features": x.numpy()})[0]
    torch.testing.assert_close(torch.from_numpy(result), expected)


def test_grouped_forwards_keep_per_draw_highlight_reductions_and_gradients():
    from train_native_backbone import forward_losses

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Conv2d(4, 3, 1)

        def set_noise(self, shot, read):
            self.offset = (shot + read.sqrt()).view(-1, 1, 1, 1)

        def forward(self, raw, variance, colors, wb, matrix, *, saturation_cutoff, return_gat):
            rgb = self.head(raw) + self.offset + saturation_cutoff[:, :1]
            return torch.nn.functional.interpolate(rgb, scale_factor=2, mode="nearest")

    torch.manual_seed(147)
    model = Probe()
    batches = [
        {
            "raw": torch.rand(4, 4, 16, 16),
            "target": torch.rand(4, 3, 32, 32),
            "colors": torch.tensor([[0, 1, 1, 2]]).expand(4, -1),
            "wb": torch.ones(4, 3),
            "matrix": torch.eye(3).expand(4, -1, -1),
            "mask": None,
            "shot": torch.full((4,), shot),
            "read": torch.full((4,), shot**2),
            "saturation_cutoff": torch.full((4, 4, 1, 1), cutoff),
        }
        for shot, cutoff in ((0.0, 0.99), (0.001, 0.3))
    ]
    expected = []
    for b in batches:
        y, (loss,) = forward_losses(model, [b])
        expected.append(y.detach())
        (loss / 2).backward()
    grad = model.head.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    y, losses = forward_losses(model, batches)
    torch.stack(losses).mean().backward()
    torch.testing.assert_close(y, torch.cat(expected))
    torch.testing.assert_close(model.head.weight.grad, grad)


def test_slow_checkpoint_review_allows_another_learner_to_finish(tmp_path, monkeypatch):
    from threading import Event

    import run_native_bakeoff as queue

    review_started, trained = Event(), Event()
    completed = []
    steps = {"xrestormer": 50, "nafx": 0}
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/native-bakeoff-schedule.json").write_text(
        json.dumps({"active_runs": list(steps)})
    )
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "RUNS", {name: (name, 1, 50, ()) for name in steps})
    monkeypatch.setattr(queue, "progress", lambda name: {"step": steps[name], "active_seconds": 0})

    def review(name, step):
        if name == "xrestormer":
            review_started.set()
            assert trained.wait(timeout=5)
        completed.append((name, step))

    def train(argv, log):
        assert argv[1] == "nafx" and review_started.wait(timeout=5)
        steps["nafx"] = 50
        trained.set()

    monkeypatch.setattr(queue, "review_checkpoint", review)
    monkeypatch.setattr(queue, "run", train)
    queue.main()
    assert completed == [("xrestormer", 50), ("nafx", 50)]


def test_optimizer_slice_finishes_only_a_short_tail(tmp_path, monkeypatch):
    import run_native_bakeoff as queue

    monkeypatch.setattr(queue, "ROOT", tmp_path)
    # At the twelve-second fallback an X-Restormer slice normally takes 20 updates.
    assert queue.slice_updates("xrestormer", "xrestormer", 3) == 3
    assert queue.slice_updates("xrestormer", "xrestormer", 25) == 25
    assert queue.slice_updates("xrestormer", "xrestormer", 26) == 20
