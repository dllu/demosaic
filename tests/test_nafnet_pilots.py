import fcntl
import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_nafnet_detail as queue
import run_nafnet_pilots as pilots
from audit_nafnet_pilots import TailControl, seam_mask
from benchmark_nafnet_pilot import batch
from nafnet_continuation_data import read
from nafnet_detail_data import detail_domain, detail_risk, stage_plan
from nafnet_directional_training import optical_risk
from train_nafnet_detail import teacher_weight

from demosaic.backbones.native_nafnet import ConditionedStage, NAFBlock
from demosaic.naf_engine import NativePatchEngines
from demosaic.read_likelihood import ReadLikelihood
from demosaic.unified_gat import signed_gat


def test_pilot_changes_are_cumulative_except_for_identity():
    cfg = read(queue.CONFIG)
    assert cfg["followups"][-1] == "envelope"
    assert cfg["pilots"] == ["fade", "balance", "film"]
    envelope, fade, balance, film = [stage_plan(cfg, k) for k in ("envelope", *cfg["pilots"])]
    assert fade == {**envelope, **cfg["fade"]}
    assert balance == {**fade, **cfg["balance"]}
    assert film == {**balance, **cfg["film"]}
    assert teacher_weight(envelope, 12000, True) == 1
    for plan in (fade, balance, film):
        assert teacher_weight(plan, 1, True) == 0
        assert [teacher_weight(plan, i, False) for i in (1, 4000, 6000, 8000, 12000)] == [
            1,
            1,
            0.5,
            0,
            0,
        ]


def test_curriculum_counts_keep_measured_coverage():
    def counts(flag):
        return Counter(
            detail_domain(i, 20261223 + (320000 + i) * 8192, flag) for i in range(1, 12001)
        )

    old, new = counts(False), counts(True)
    assert (old["repeat"], old["strand"]) == (1414, 1242)
    for k in ("paired", "native", "flat", "optical", "pixelshift"):
        assert new[k] == old[k] > 0
    assert (new["repeat"], new["fine"], new["strand"], new["photo"]) == (3016, 1228, 1202, 1154)


def test_multiscale_cost_separates_bias_and_variance():
    b = batch("repeat", 48, "cpu")
    z = signed_gat(b["target"], b["shot"], b["read"])
    assert detail_risk(z, b, multiscale=True) == 0
    for noise in (torch.ones(4), torch.tensor([1.0, -1.0, 1.0, -1.0])):
        pred = (z + 0.004 * noise[:, None, None, None]).requires_grad_()
        loss = detail_risk(pred, b, multiscale=True)
        assert loss > detail_risk(pred, b)
        loss.backward()
        assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_fine_pair_is_coupled_and_has_a_local_difference():
    b = batch("fine", 64, "cpu")
    a, c = b["target"].chunk(2)
    changed = (a != c).any(1)
    assert changed.any() and not changed.all()
    equal = ~torch.nn.functional.pixel_unshuffle(changed[:, None].float(), 2).bool()
    left, right = b["raw"].chunk(2)
    assert torch.equal(left[equal], right[equal])
    assert detail_risk(signed_gat(b["target"], b["shot"], b["read"]), b, ring_loss=True) == 0


def test_unclipped_proposals_receive_gradients_even_with_perfect_final():
    b = batch("optical", 48, "cpu")
    z = signed_gat(b["target"], b["shot"], b["read"])
    stages = {name: (z + 2).requires_grad_() for name in ("optical", "proposal")}
    loss = optical_risk(z, b, stages=stages, edge_weight=0.12)
    assert loss > optical_risk(z, b)
    loss.backward()
    assert all(torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0 for t in stages.values())


def test_film_initialization_and_per_image_modulation():
    block = NAFBlock(8, 8)
    torch.nn.init.ones_(block.beta)
    x = torch.randn(1, 8, 16, 16).expand(2, -1, -1, -1)
    with torch.no_grad():
        before = block(x)
        block.film = torch.nn.Linear(64, 16)
        block.film.weight.zero_()
        block.film.bias.zero_()
    group = ConditionedStage(block)
    code = torch.stack([torch.zeros(64), torch.ones(64)])
    actual = group(x, code)
    assert torch.equal(actual, before)
    actual.sum().backward()
    assert block.film.weight.grad.abs().sum() > 0
    with torch.no_grad():
        block.film.weight[1, 1] = 0.5
    assert torch.equal(group(x, code)[0], before[0])
    assert not torch.equal(group(x, code)[1], before[1])


def test_tail_ablation_distinguishes_ordinary_and_impulse():
    raw = torch.tensor([[[[-0.002, 0.001], [-0.009, 0.001]]]])
    likelihood = ReadLikelihood(0.00075, 3.0)
    full = likelihood.marginalize(raw, 1e-6)
    gated = TailControl(likelihood, "impulse").marginalize(raw, 1e-6)
    assert torch.equal(TailControl(likelihood, "off").marginalize(raw, 1e-6), raw)
    assert gated[0, 0, 0, 0] == raw[0, 0, 0, 0] != full[0, 0, 0, 0]
    assert gated[0, 0, 1, 0] == full[0, 0, 1, 0] != raw[0, 0, 1, 0]


def test_seams_include_padded_end_and_short_final_batch():
    mask = seam_mask((8746, 11662), [440, 200, 100, 1], 512, 64)
    assert mask.sum() == 64 and mask[0, 8] and not mask[0, 72]
    record = {
        "size": 512,
        "batch_size": 8,
        "overlap": 64,
        "single_pass": True,
        "singleton_rms": 0.0001,
        "rows": [{"engine": {"rms": 0.00002, "warmed_ms": [8.0]}}] * 3,
    }
    assert pilots.estimate_trial(record) == 0.520
    assert pilots.estimate_trial({**record, "size": 384}) == 1.04
    with pytest.raises(ValueError):
        pilots.estimate_trial({**record, "singleton_rms": 0.0011})


def test_replay_binds_new_data_and_counts_only_outputs(monkeypatch):
    captures = []

    class Graph:
        def __init__(self, fn, inputs):
            self.fn = fn
            captures.append(len(inputs[0]))

        def __call__(self, *args):
            return self.fn(*args)

    monkeypatch.setattr("demosaic.tile_graph.TileGraph", Graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    engine = NativePatchEngines(
        {(8, 8): lambda x, c: [x + c[:, 0, None, None, None]]}, "cpu", batch=4, replay=True
    )
    for i, n in enumerate([4, 4, 1, 4]):
        assert (engine(torch.zeros(n, 1, 8, 8), torch.full((n, 64), float(i))) == i).all()
    assert captures == [4, 1] and engine.tiles == 13


def test_handoff_requires_both_lock_and_terminal_receipt(tmp_path, monkeypatch):
    cfg = read(queue.CONFIG)
    for key in cfg["pilots"]:
        folder = tmp_path / (key + "-native-source")
        folder.mkdir()
        (folder / "configs").symlink_to(Path("configs").resolve())
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(queue, "PILOTS", False)
    monkeypatch.setattr(queue, "FOLLOWUPS", False)
    status = tmp_path / "selective-status.json"
    queue.publish(status, {"state": "failed"})
    waiting = threading.Event()
    calls = []
    monkeypatch.setattr(queue, "status", lambda *a, **kw: waiting.set())

    def restart(seconds):
        assert calls == []
        with (tmp_path / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue.publish(status, {"state": pilots.DONE})

    monkeypatch.setattr(pilots.time, "sleep", restart)
    monkeypatch.setattr(pilots, "execute", calls.append)
    with (tmp_path / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t = threading.Thread(target=pilots.supervise, daemon=True)
        t.start()
        assert waiting.wait(3) and calls == []
        with pytest.raises(BlockingIOError):
            pilots.supervise()
    t.join(3)
    assert not t.is_alive() and calls == [cfg]


def test_speed_screen_times_one_winner_and_control_using_same_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(pilots, "ROOT", tmp_path)
    monkeypatch.setattr(pilots, "OUT", tmp_path / "audit")
    monkeypatch.setattr(queue, "WORK", tmp_path)
    ck = tmp_path / "test.safetensors"
    ck.write_bytes(b"probe")
    sha = queue.digest(ck)
    timed = []

    def fake_run(cmd, log, **kwargs):
        def arg(name):
            return cmd[cmd.index(name) + 1]

        batch = arg("--batch-size")
        size = arg("--size" if "--size" in cmd else "--trial-size")
        level = arg("--builder-level")
        graph = "--trunk-replay" in cmd
        key = pilots.trial_name(size, batch, level, graph)
        path = tmp_path / "trt" / sha / key / "benchmark.json"
        if "--size" in cmd:
            path.parent.mkdir(parents=True)
            # Select 384 B4 with graph, by construction.
            ms = 1 if (size, batch, graph) == (384, 4, True) else 100
            row = {"engine": {"rms": 1e-5, "warmed_ms": [ms]}}
            record = {
                "checkpoint_sha256": sha,
                "size": size,
                "batch_size": batch,
                "builder_level": level,
                "trunk_replay": graph,
                "overlap": 64,
                "single_pass": True,
                "singleton_rms": 1e-6,
                "rows": [row] * 3,
            }
            queue.publish(cmd[2], record)
            queue.publish(path, record)
        else:
            scene = arg("--scene")
            timed.append((key, scene))
            queue.publish(
                cmd[2],
                {
                    "checkpoint": sha,
                    "benchmark_sha256": queue.digest(path),
                    "scene": scene,
                    "exports": [{}] * 4,
                },
            )

    monkeypatch.setattr(pilots, "run", fake_run)
    pilots.speed(ck)
    teacher = tmp_path / "teacher.safetensors"
    teacher.write_bytes(b"unpruned")
    sha = queue.digest(teacher)
    pilots.speed(teacher, matched=(384, 4, 4, True))
    assert timed == [
        (k, scene)
        for k in ("trial-512-b1-l2", "trial-384-b4-l4-graph", "trial-384-b4-l4-graph")
        for scene in ("cab", "platform")
    ]
    assert len(read(pilots.OUT / "speed/screen.json")["compute_proxy_seconds"]) == 9
