import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_sensor_backbones import digest
from nafnet_continuation_data import CONFIG, frozen_photos, parent_endpoint, read, schedule
from run_nafnet_continuation import missing_inputs
from train_nafnet_continuation import loss


def test_schedule_and_prerequisites(tmp_path, monkeypatch):
    cfg = read(CONFIG)
    b = cfg["stage1b"]
    assert schedule(b, 1) == (256, b["lr_peak"] / b["warmup"])
    assert schedule(b, 1000) == schedule(b, 120000) == (256, 1e-4)
    assert schedule(b, 120001) == schedule(b, 180000) == (320, 1e-4)
    assert schedule(b, 220000)[1] < schedule(b, 200000)[1]
    assert schedule(b, 240000) == (320, 5e-6)
    monkeypatch.chdir(tmp_path)
    assert len(missing_inputs({**cfg, "corpus": str(tmp_path)})) == 4


def test_final_release_and_replay_required(tmp_path):
    release = tmp_path / "release-v1"
    release.mkdir()
    sample = np.zeros((8, 8, 3), dtype=np.uint16)
    img = release / "image.npy"
    np.save(img, sample)
    holes = tmp_path / "holdouts.json"
    holes.write_text('{"photos": []}')
    manifest = release / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "q",
                "title": "Photo",
                "split": "train",
                "color_space": "linear-sRGB",
                "dtype": "uint16",
                "sampling_probability": 1.0,
                "shape": list(sample.shape),
                "cache": img.name,
                "cache_sha256": digest(img),
            }
        )
    )
    attribution = release / "attribution.csv"
    attribution.write_text("id\nq\n")
    receipt = release / "receipt.json"
    finish = tmp_path / "completion.json"

    def bind(final):
        receipt.write_text(
            json.dumps(
                {
                    "snapshot": release.name,
                    "final": final,
                    "photos": 1,
                    "settings": {"prepare": json.dumps({"holdouts": digest(holes)})},
                    "files": {p.name: digest(p) for p in (manifest, attribution)},
                }
            )
        )
        finish.write_text(
            json.dumps(
                {
                    "snapshot_receipt_sha256": digest(receipt),
                    "seed": 3,
                    "patch_size": 8,
                    "verified_draws": [
                        {
                            "position": 10,
                            "id": "q",
                            "patch_sha256": hashlib.sha256(sample).hexdigest(),
                        }
                    ],
                }
            )
        )

    bind(False)
    with pytest.raises(ValueError, match="completed"):
        frozen_photos(tmp_path, release.name, 12)
    bind(True)
    photos, identity = frozen_photos(tmp_path, release.name, 12)
    assert photos.seed == 12 and identity["manifest_sha256"] == digest(manifest)
    holes.write_text('{"photos":[{"id":"q"}]}')
    bind(True)
    with pytest.raises(ValueError, match="protected"):
        frozen_photos(tmp_path, release.name, 12)


def test_parent_binds_exact_completed_ema(tmp_path):
    directory = tmp_path / "nafnet-warm"
    directory.mkdir()
    cfg = directory / "recipe.json"
    cfg.write_text(json.dumps({"run_name": directory.name, "steps": 80000, "batch": 32}))
    ck = directory / "nafnet-warm-080000.safetensors"
    save_file(
        {"x": torch.zeros(1)},
        ck,
        metadata={
            "recipe": digest(cfg),
            "backbone": "nafnet",
            "weights": "EMA",
            "step": "80000",
            "architecture": "NativeSensorBackbone",
        },
    )
    r = {
        "complete": True,
        "step": 80000,
        "examples": 2560000,
        "recipe": digest(cfg),
        "checkpoint": ck.name,
        "sha256": digest(ck),
    }
    ck.with_suffix(".json").write_text(json.dumps(r))
    assert parent_endpoint(directory, 80000, digest(cfg))[1] == digest(ck)
    ck.with_suffix(".json").write_text(json.dumps({**r, "complete": False}))
    with pytest.raises(ValueError, match="completed"):
        parent_endpoint(directory, 80000, digest(cfg))


def test_optics_pair_has_trainable_response_and_preserves_blind_output():
    from paired_optical_training import optical_pair
    from unified_frame_training import calibrate_adc

    from demosaic.native_optical import OpticalNAFNet
    from demosaic.unified_backbone import NativeSensorBackbone

    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(17)
    photo = torch.randint(65536, (1, 128, 128, 3), generator=g)
    b = optical_pair(photo, 64, g, 0.00045, 4e-7, shared_psf=True, pupil_model="circular")
    calibrate_adc(b, g, states=2)
    model = OpticalNAFNet().requires_grad_(False)
    model.set_radiometry([[0, 0, 1], [0.1, 0, 1]])
    model.set_electron_anchors([[0.0001, 1e-7], [0.001, 1e-6]])
    model.optical_head.requires_grad_(True)
    model.set_noise(b["shot"], b["read"])
    args = (b["raw"], None, b["colors"], b["wb"], b["matrix"])
    with torch.no_grad():
        blind = NativeSensorBackbone.forward(model, *args)
    value = loss(model, b, optics=True)
    value.backward()
    grad = model.optical_head[-1].weight.grad
    assert value.isfinite() and grad.isfinite().all() and grad.abs().max() > 0
    torch.optim.AdamW(model.optical_head.parameters(), lr=1e-3).step()
    with torch.no_grad():
        assert torch.equal(blind, model(*args))
        correction = model(*args, blur_sigma=b["sigma"]) - blind
        assert torch.count_nonzero(correction[0]) == 0 and correction[1].abs().max() > 0


def test_cab_decision_and_longitudinal_counts_reuse_bound_audit(tmp_path, monkeypatch):
    import run_nafnet_continuation as queue

    monkeypatch.chdir(tmp_path)
    queue.WORK.mkdir(parents=True)
    reg = Path("configs/fixed-qualitative.json")
    reg.parent.mkdir()
    reg.write_text(
        json.dumps(
            {"scenes": {"cab": {"profiles": ["nominal", "station"], "regions": ["left", "right"]}}}
        )
    )
    ck = Path("parent.safetensors")
    ck.write_bytes(b"test checkpoint")
    name = queue.label(ck)
    fixed = Path(".cache/fixed-qualitative/runs") / (name + "-cab")
    fixed.mkdir(parents=True)
    (fixed / "receipt.json").write_text("{}")
    directory = Path("docs/results") / name / "shadow-specks"
    directory.mkdir(parents=True)
    board = directory / "cab-specks.png"
    board.write_bytes(b"native board")
    cases = {
        f"cab/{p}/{r}": {
            "quality_specks": 0,
            "models": {
                name + "-cab": {
                    "checkpoint_sha256": digest(ck),
                    "original_specks": 0,
                    "edited_specks": 0,
                }
            },
        }
        for p in ("nominal", "station")
        for r in ("left", "right")
    }
    audit = {"registry_sha256": digest(reg), "board_sha256": digest(board), "cases": cases}
    path = directory / "cab-specks.json"
    path.write_text(json.dumps(audit))
    queue.speck_check(ck, decide=True)
    decision = queue.WORK / "cab-tail-decision.json"
    assert not read(decision)["enabled"]
    decision.unlink()
    cases["cab/nominal/right"]["models"][name + "-cab"]["original_specks"] = 2
    path.write_text(json.dumps(audit))
    queue.speck_check(ck, decide=True)
    assert read(decision)["enabled"]
    queue.speck_check(ck)
    assert read(directory / "vs-80k.json")["cases"]["cab/nominal/right"]["parent_original"] == 2


def test_negative_only_calibration_preserves_clean_sites_and_targets():
    from sensor_tail_training import SensorTailCalibration

    from demosaic.cfa import mosaic

    tail = SensorTailCalibration(
        {side: {"probability": 0.05, "quantiles": [5.1, 7.0]} for side in ("negative", "positive")},
        "cpu",
    )
    colors = torch.tensor([[0, 1, 1, 2], [0, 1, 1, 2]])
    target = torch.full((2, 3, 64, 64), 0.008)
    raw = mosaic(target, colors)
    b = {
        "domain": "photo",
        "target": target.clone(),
        "raw": raw.clone(),
        "colors": colors,
        "shot": torch.tensor([0.001, 0]),
        "read": torch.tensor([1e-5, 0]),
    }
    tail.apply(b, torch.Generator().manual_seed(30), negative_only=True)
    assert torch.equal(b["target"], target) and torch.equal(b["raw"][1], raw[1])
    assert torch.all(b["raw"] <= raw) and (b["raw"][0] < 0).any()
