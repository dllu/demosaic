"""Invariants of the detector-residual arm, including trained nonzero coefficients."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_nafnet_detail as queue
import run_nafnet_reconstruction as handoff
from nafnet_continuation_data import read
from nafnet_detail_data import stage_plan, strand_pair

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.innovation import InnovationDecoder
from demosaic.sensor_optics import DetectorGrid
from demosaic.unified_gat import signed_gat
from demosaic.unified_naf import detector_blur


@pytest.mark.parametrize("optical", [False, True])
def test_after_learning_correct_detector_observations_cannot_change_rgb(optical):
    torch.manual_seed(593)
    colors = torch.stack([color_indices(p) for p in PATTERNS])
    b = len(colors)
    rgb = torch.rand(b, 3, 48, 48) * 0.7 + 0.1
    shot = torch.tensor(0.00128).view(1, 1, 1, 1)
    read_var = torch.tensor(6.5536e-6).view(1, 1, 1, 1)
    z = signed_gat(rgb, shot, read_var)
    flow = torch.rand(b, 4, 48, 48) - 0.5 if optical else None
    psf = torch.rand(b, 3, 1, 1) if optical else torch.zeros(1, 3, 1, 1)
    raw = mosaic(rgb, colors)
    grid = DetectorGrid(raw, colors, flow) if optical else None
    if grid:
        raw = grid.project(detector_blur(rgb, psf))
    model = InnovationDecoder()

    def run(x, valid):
        return model(z, x, colors, valid, shot, read_var, flow, psf, grid)

    valid = torch.ones_like(raw, dtype=torch.bool)
    changed = raw.clone()
    changed[:, 0, 12, 12] += 0.1
    initial = run(changed, valid)
    assert torch.equal(z, initial)
    initial.square().mean().backward()
    assert model.readout.weight.grad.abs().max() > 0
    torch.nn.init.normal_(model.readout.weight)
    assert torch.equal(run(raw, valid), z)
    assert torch.equal(run(changed, changed == raw), z)
    delta = run(changed, valid) - z
    assert delta.abs().flatten(1).amax(1).min() > 0
    delta[..., 12:36, 12:36] = 0
    assert not delta.any()
    zeros = torch.zeros_like(shot)
    assert torch.equal(model(rgb, changed, colors, valid, zeros, zeros, flow, psf, grid), rgb)


def test_general_geometry_coupled_draws_are_deterministic_and_local():
    rgb = torch.full((16, 3, 96, 96), 0.1)
    for fine in (True, False):

        def sample(fine=fine):
            return strand_pair(
                rgb, torch.Generator().manual_seed(320), fine=fine, general_geometry=True
            )

        result = sample()
        assert torch.equal(result, sample())
        first, second = result.chunk(2)
        assert 0 < (first != second).float().mean() < 0.3


def test_learned_handoff_requires_completed_sensor_group(monkeypatch, tmp_path):
    cfg = read(queue.CONFIG)
    a, b = [stage_plan(cfg, key) for key in cfg["learned_trials"]]
    assert a["general_geometry"] and a["restore_photo_share"]
    assert a.pop("run_name") != b.pop("run_name")
    assert b["sensor_architecture"].pop("decoder") == "innovation"
    assert a["sensor_architecture"].pop("decoder") == "base"
    assert a == b
    for stage in cfg["learned_trials"]:
        folder = tmp_path / (stage + "-native-source")
        folder.mkdir()
        (folder / "configs").symlink_to(Path("configs").resolve())
    for name, value in {
        "WORK": tmp_path,
        "LEARNED": True,
        "SENSOR": False,
        "RECONSTRUCTION": False,
        "FOLLOWUPS": False,
    }.items():
        monkeypatch.setattr(queue, name, value)
    calls = []
    monkeypatch.setattr(handoff, "verified_teacher", lambda cfg: queue.CONFIG)
    monkeypatch.setattr(handoff, "replay_exports", lambda cfg: calls.append("export"))
    monkeypatch.setattr(handoff, "run", lambda cmd, *args: calls.append("test-" + cmd[-1]))
    monkeypatch.setattr(queue, "run_stage", lambda cfg, name, *args: calls.append(name))
    queue.publish(tmp_path / "sensor-status.json", {"state": handoff.DONE})
    handoff.supervise()
    assert calls == ["test-generalbase", "test-innovation", "export", "generalbase", "innovation"]
    assert read(tmp_path / "learned-status.json")["state"] == handoff.DONE


def test_frame_scalars_do_not_alias_different_values_or_tensor_inputs():
    from demosaic.tile_graph import FrameScalars

    with FrameScalars():
        sensor = torch.as_tensor(0.125, dtype=torch.float32)
        assert sensor is torch.as_tensor(0.125, dtype=torch.float32)
        assert sensor is not torch.as_tensor(0.25, dtype=torch.float32)
        assert sensor is not torch.as_tensor(0.125, dtype=torch.float64)
        other = torch.tensor(0.125)
        assert torch.as_tensor(other) is other


def test_malvar_cached_inference_kernels_are_safe_for_backward():
    from demosaic.cfa import _malvar_kernels, malvar
    from demosaic.sensor_optics import _guide_kernels

    _malvar_kernels.cache_clear()
    _guide_kernels.cache_clear()
    colors = color_indices("GBRG")[None]
    x = torch.randn(1, 4, 12, 16, requires_grad=True)
    with torch.inference_mode():
        y = malvar(x, colors)
        weights = _guide_kernels(x.device, x.dtype)
    assert not any(t.is_inference() for t in weights)
    result = malvar(x, colors)
    assert torch.equal(y, result)
    result.sum().backward()
    assert x.grad.isfinite().all()


def test_replay_benchmark_rejects_different_files(monkeypatch, tmp_path):
    cfg = read(queue.CONFIG)
    checkpoint = tmp_path / "nafnet-film-012000.safetensors"
    monkeypatch.setattr(queue, "WORK", tmp_path)
    monkeypatch.setattr(handoff, "parent_endpoint", lambda *args: (checkpoint, "abc", None, None))
    queue.publish(tmp_path / (queue.label(checkpoint) + "-review.json"), {"checkpoint": "abc"})

    monkeypatch.chdir(tmp_path)
    engine = Path("docs/results") / queue.label(checkpoint) / "local32-engine.json"
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"film")

    def fake(cmd, log):
        graph = "--native-optical-graph" in cmd
        scene = cmd[cmd.index("--scene") + 1]
        row = {
            "mode": "unified",
            "tiff_sha256": str(graph),
            "receipt": {"cuda_tile_graphs": int(graph)},
        }
        queue.publish(
            cmd[2],
            {
                "checkpoint": "abc",
                "benchmark_sha256": queue.digest(engine),
                "source_sha256": scene,
                "scene": scene,
                "exports": [row, row],
                "status": "completed paired full-frame exports",
            },
        )

    monkeypatch.setattr(queue, "run", fake)
    with pytest.raises(ValueError, match="changed the RGB16"):
        handoff.replay_exports(cfg)
