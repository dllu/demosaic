"""Compare each packed deployment plan against its checkpoint on held-out CFA patterns."""

import argparse
import hashlib
import json
from pathlib import Path

import tensorrt as trt
import torch

from demosaic.cfa import PATTERNS, color_indices
from demosaic.inference import load_checkpoint
from demosaic.trt_inference import prepare_tensorrt
from demosaic.unfolded import scene_preview


def main(args):
    model, state = load_checkpoint(args.checkpoint, "cuda")
    model.eval()
    receipt = prepare_tensorrt(
        model, state, args.plans, tile=1024, batch_size=1, precision="float16"
    )
    engine = model.packed_engine
    inspector = engine.engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    fp8 = [
        {"layer": l["Name"], "type": l.get("LayerType"), "tactic": l.get("TacticName")}
        for l in layers
        if any("FP8" in str(v).upper() for v in l.get("Inputs", []) + l.get("Outputs", []))
    ]
    g = torch.Generator(device="cuda").manual_seed(325676)
    wb = torch.tensor([[1.6, 1, 1.25]], device="cuda")
    mat = torch.eye(3, device="cuda")[None]
    rows = []
    for i, pattern in enumerate(PATTERNS):
        shot, read = (0.0, 0.0) if i % 2 else (0.00128, 6.5536e-6)
        model.set_noise(shot, read)
        colors = color_indices(pattern, device="cuda")[None]
        raw = (torch.rand((1, 4, 512, 512), generator=g, device="cuda") - 0.04) * (
            1.08 if i < 2 else 0.03
        )
        var = raw.clamp_min(0) * shot + read
        guide = model.packed_scene_embedding(
            scene_preview(raw, colors, wb, mat, 224 if model.context is not None else 32)
        )
        model.packed_engine = None
        control = model(raw, var, colors, wb, mat, scene_embedding=guide)
        model.packed_engine = engine
        compiled = model(raw, var, colors, wb, mat, scene_embedding=guide)
        delta = (compiled - control).float().abs()
        rows.append(
            {
                "pattern": pattern,
                "shot": shot,
                "read": read,
                "mean_linear": float(delta.mean()),
                "p99_linear": float(torch.quantile(delta.flatten(), 0.99)),
                "max_linear": float(delta.max()),
            }
        )
    args.out.write_text(
        json.dumps(
            {
                "checkpoint_sha256": state["loaded_sha256"],
                "plan_sha256": receipt["sha256"],
                "layer_count": len(layers),
                "fp8_io_layers": fp8,
                "inspector_sha256": hashlib.sha256(
                    json.dumps(layers, sort_keys=True).encode()
                ).hexdigest(),
                "seed": 325676,
                "policy": "Same eager FP16 and deployed TensorRT inputs, native tile and guide; synthetic probes, not PSNR panels.",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plans", type=Path, default=Path(".cache/unfolded-research/plans"))
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        main(p.parse_args())
