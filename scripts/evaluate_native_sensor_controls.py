"""Apply the registered distant-lamp and sensor-geometry interventions to a native spectral model."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

import evaluate_frame_controls as frozen
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from demosaic.unified_naf import SensorNAF
from demosaic.unified_camera_stem import CameraStemGAT
from fixed_qualitative import sha


@contextmanager
def native_ablation(model, mode):
    if mode == "full":
        yield
        return
    if mode == "no attention":
        if isinstance(model, CameraStemGAT):
            with patch.dict(model.backbone.m_body._modules, {"nonlocal": torch.nn.Identity()}):
                yield
            return
        with patch.object(model, "attention", torch.nn.Identity()):
            yield
        return
    # The first twelve metadata entries are log WB and camera matrix minus identity.
    # The first 21 native channels have the same layout in both encoder arrangements.
    if isinstance(model, CameraStemGAT):
        layer = model.stem
        # Full calibrated input ordering is measured/mask, three photometry anchors,
        # log WB and matrix, original sites, native saturation, optics, and spectra.
        channels = {"no saturation bits": slice(24, 27), "neutral WB and matrix": slice(9, 21)}[
            mode
        ]
    elif mode == "no saturation bits":
        layer = getattr(model, "native_features", model.stem)
        channels = slice(9, 12)
    elif mode == "neutral WB and matrix":
        layer = model.metadata
        channels = slice(0, 12)
    else:
        raise ValueError(f"Unknown sensor intervention {mode!r}")

    def remove_inputs(module, args):
        features = args[0].clone()
        features[:, channels] = 0
        if isinstance(model, CameraStemGAT) and mode == "neutral WB and matrix":
            features[:, [12, 16, 20]] = 1
        return (features, *args[1:])

    handle = layer.register_forward_pre_hook(remove_inputs)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if sha(Path(frozen.__file__)) != plan["program_sha256"]:
        raise ValueError("Registered simulator changed")
    model, binding, _ = load_unified(a.checkpoint, sha(a.checkpoint), device="cuda")
    if not isinstance(model, (SensorNAF, CameraStemGAT)):
        raise TypeError("Supply a native sensor model")
    rows = {}
    with patch.object(frozen, "ablation", native_ablation):
        for name, groups in plan["panels"].items():
            rows[name] = []
            for i, group in enumerate(groups):
                scene = frozen.contents(plan, group)
                with ieee_fp32(), torch.autocast("cuda", torch.float16):
                    if name == "geometry":
                        row = frozen.geometry(model, True, scene, group, i)
                    else:
                        row = frozen.lamps(model, "frame", scene, group, i)
                rows[name].append(row)
    result = {
        "checkpoint": binding["loaded_sha256"],
        "plan_sha256": sha(a.plan),
        "frozen_simulator_sha256": plan["program_sha256"],
        "evaluator_sha256": sha(Path(__file__)),
        "precision": "CUDA FP16 convolution autocast, FP32 sensor operations and reported errors",
        "rows": rows,
    }
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
