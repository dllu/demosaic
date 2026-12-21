import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from demosaic import release_models, restore


def test_release_modes_match_registry_and_benchmark_geometry(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMOSAIC_MODEL_DIR", str(tmp_path))
    registry = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/current-model.json").read_text()
    )
    default = restore.parser().parse_args(["infer", "input.raf", "output.tif"]).mode
    assert default == registry["default_inference_mode"] == "fast"
    installed = registry["local_inference_default"]
    (tmp_path / installed["file"]).touch()
    parser = restore.parser()
    argv = ["infer", "input.raf", "output.tif"]
    assert parser.parse_args(argv).mode == installed["mode"] == "quality2"
    assert release_models.mode_digest("quality2") == installed["sha256"]
    for mode in ("fast", "quality", "direct-ca", "spectral-ca", "unified"):
        assert parser.parse_args([*argv, "--mode", mode]).mode == mode
    assert {k: v.sha256 for k, v in release_models.MODES.items()} == {
        k: v["sha256"] for k, v in registry["release_weights"].items()
    }
    assert {
        (key, mode.tile, mode.overlap, mode.batch_size)
        for key, mode in release_models.MODES.items()
    } == {("fast", 1472, 16, 1), ("quality", 512, 64, 4)}


def test_download_installs_verified_weights_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMOSAIC_MODEL_DIR", str(tmp_path))
    body = b"test weights"
    spec = replace(release_models.MODES["fast"], sha256=hashlib.sha256(body).hexdigest())
    monkeypatch.setitem(release_models.MODES, "fast", spec)
    monkeypatch.setattr(release_models, "urlopen", lambda *a, **kw: io.BytesIO(b"partial"))
    with pytest.raises(ValueError, match="SHA256"):
        release_models.checkpoint_path("fast")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(release_models, "urlopen", lambda *a, **kw: io.BytesIO(body))
    path = release_models.checkpoint_path("fast")
    monkeypatch.setattr(
        release_models, "urlopen", lambda *a, **kw: pytest.fail("unexpected download")
    )
    assert path.name == "fast.safetensors"
    assert release_models.checkpoint_path("fast").read_bytes() == body


def test_wrong_local_checkpoint_is_rejected_before_loading(tmp_path):
    from demosaic.inference import load_checkpoint

    path = tmp_path / "fast.safetensors"
    path.write_bytes(b"corrupt header")
    with pytest.raises(ValueError, match="Unexpected checkpoint SHA256"):
        load_checkpoint(path, expected_sha256=release_models.MODES["fast"].sha256)


def test_public_cli_checks_sidecar_collision_and_noise_coefficients(tmp_path):
    raw = tmp_path / "bayer.npy"
    np.save(raw, np.zeros((64, 64), dtype=np.uint16))
    args = restore.parser().parse_args(
        ["infer", str(raw), str(tmp_path / "photo.tif"), "--shot", "0"]
    )
    with pytest.raises(ValueError, match="both --shot and --read"):
        restore.read_observation(args)
    args.noise_profile = tmp_path / "photo.json"
    with pytest.raises(ValueError, match="distinct paths"):
        restore.destinations(args, tmp_path / "fast.safetensors")
