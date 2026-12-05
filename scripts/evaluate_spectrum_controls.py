"""Replay the registered sensor interventions with the spectrum projection disabled in its ablation."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch

import evaluate_frame_controls as frozen
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from fixed_qualitative import sha


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if sha(Path(frozen.__file__)) != plan["program_sha256"]:
        raise ValueError("Registered sensor interventions changed")
    model, binding, _ = load_unified(args.checkpoint, sha(args.checkpoint), device="cuda")
    if model.spectrum is None:
        raise ValueError("Expected a green-spectrum bottleneck")
    original = frozen.ablation

    @contextmanager
    def ablation(model, mode):
        if mode == "no attention":
            block = model.spectrum
            try:
                model.spectrum = None
                yield
            finally:
                model.spectrum = block
        else:
            with original(model, mode):
                yield

    rows = {}
    # Reuse the exact registered simulation, exposure gains, geometry and metrics.
    # Only the identity of the disabled bottleneck changes between these model families.
    with patch.object(frozen, "ablation", ablation):
        for name, groups in plan["panels"].items():
            rows[name] = []
            for index, group in enumerate(groups):
                scene = frozen.contents(plan, group)
                with ieee_fp32(), torch.autocast("cuda", torch.float16):
                    if name == "geometry":
                        row = frozen.geometry(model, True, scene, group, index)
                    else:
                        row = frozen.lamps(model, "frame", scene, group, index)
                        row["metrics"]["no green spectrum"] = row["metrics"].pop("no attention")
                rows[name].append(row)
    result = dict(
        checkpoint=binding["loaded_sha256"],
        plan_sha256=sha(args.plan),
        rows=rows,
        evaluator_sha256=sha(Path(__file__)),
        frozen_simulator_sha256=plan["program_sha256"],
        precision="CUDA FP16 convolution autocast, FP32 signed GAT, Fourier transform, inverse and metrics",
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
