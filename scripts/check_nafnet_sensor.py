"""Verify CPU sensor trial reload and feature alignment on a synthetic paired optical crop."""

import copy
import gc
import json
import tempfile
from pathlib import Path

import torch
from benchmark_nafnet_pilot import batch
from benchmark_sensor_backbones import ROOT, digest
from nafnet_continuation_data import read
from nafnet_detail_data import stage_plan
from safetensors import safe_open
from safetensors.torch import save_file
from sensor_supervision import attach_mosaic_head
from train_nafnet_continuation import predict
from train_nafnet_detail import feature_risk, feature_taps

from demosaic.directional_nafnet import shrink
from demosaic.sensor_architecture import configure_sensor
from demosaic.unified_inference import load_unified


def verify(out):
    cfg = read(Path("configs/nafnet-detail.json"))
    direction = cfg["directional"]
    parent = (
        ROOT
        / direction["run_name"]
        / f"{direction['run_name']}-{direction['steps']:06d}.safetensors"
    )
    teacher = load_unified(parent, cfg["selective"]["teacher_sha256"], device="cpu")[0]
    with safe_open(parent, framework="pt") as f:
        original = f.metadata()
    b = batch("optical", 48, "cpu", chart=True)
    with torch.no_grad():
        for stage in cfg["sensor_trials"] + cfg["learned_trials"] + cfg["capacity_trials"]:
            torch.manual_seed(2321)
            spec = stage_plan(cfg, stage)
            m = copy.deepcopy(teacher)
            selection = spec["student_blocks"]
            shrink(m, selection)
            arch = spec["sensor_architecture"]
            configure_sensor(m, arch)
            if spec["mosaic_weight"]:
                attach_mosaic_head(m)
            m.enable_stage_film()
            m.joint_bound = True
            m.to(memory_format=torch.channels_last)
            meta = dict(
                original,
                native_student=json.dumps(selection),
                native_sensor_architecture=json.dumps(arch),
                native_stage_film="sensor-v1",
                native_optical_readout="directional-bounded-v3",
                step="0",
            )
            tr = copy.deepcopy(teacher)
            features = [feature_taps(a, quarter=arch["scales"] == 4) for a in (m, tr)]
            y = predict(m, b, True)
            if stage == "generalbase":
                control = y.clone()
            if stage == "innovation":
                torch.testing.assert_close(y, control, rtol=0, atol=0)
            if stage == "general28":
                depth_control = y.clone()
            if stage == "gentle28":
                torch.testing.assert_close(y, depth_control, rtol=0, atol=0)
            predict(tr, b, True)
            risk = float(feature_risk(*features))
            assert torch.isfinite(y).all() and torch.isfinite(torch.tensor(risk)) and risk >= 0
            file = out / (stage + ".safetensors")
            save_file(
                {
                    k: v.contiguous()
                    for k, v in m.state_dict().items()
                    if not k.startswith("training_mosaic.")
                },
                file,
                metadata=meta,
            )
            restored = load_unified(file, digest(file), device="cpu")[0]
            assert not hasattr(restored, "training_mosaic")
            y2 = predict(restored, b, True)
            assert torch.equal(y, y2), (stage, (y - y2).abs().max())
            if stage == "innovation":
                # Also exercise the batch-one deployment convention of four
                # per-phase cutoffs, where a mistaken batch broadcast is visible.
                restored.set_noise(0.00128, 6.5536e-6)
                restored.saturation_cutoff = [0.998, 0.997, 0.999, 0.996]
                single = restored(b["raw"][:1], None, b["colors"][:1], lens_offsets=b["field"][:1])
                assert single.shape == y[:1].shape and torch.isfinite(single).all()
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "reload_max": float((y - y2).abs().max()),
                        "feature_loss": risk,
                        "parameters": sum(x.numel() for x in restored.parameters()),
                    }
                ),
                flush=True,
            )
            file.unlink()
            del m, restored, tr, features
            gc.collect()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        verify(Path(directory))
