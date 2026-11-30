"""Check CUDA quality-panel arithmetic against the CPU on one fixed batch per panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from collect_scene_primary_compact import score
from evaluate_packed_research import ARGUMENTS, CANONICAL, INDEX_SHA, sha

from demosaic.inference import load_checkpoint
from demosaic.precision import ieee_fp32


def probe(path, dest, component=None):
    assert sha(CANONICAL) == INDEX_SHA
    records = json.loads(CANONICAL.read_text())["records"]
    selected = [
        next(r for r in records if r["stage"] == stage) for stage in ("photo", "known", "unseen")
    ]
    outputs = []
    torch.set_num_threads(4)
    for device in ("cpu", "cuda"):
        model, state = load_checkpoint(path, device)
        ck = state["loaded_sha256"]
        del state
        model.eval().to(memory_format=torch.channels_last)
        if component:
            from demosaic.unfolded_flow import attach_flow

            attach_flow(model, ck, component)
        values = []
        for r in selected:
            assert sha(r["arrays"]["path"]) == r["arrays"]["sha256"]
            with np.load(r["arrays"]["path"]) as items:
                batch = {k: torch.from_numpy(items[k]).to(device) for k in items.files}
            noise = r["context"]["condition" if r["stage"] == "photo" else "noise"]
            model.set_noise(noise["shot"], noise["read"])
            y = model(*[batch[k] for k in ARGUMENTS])
            key = "srgb_psnr" if r["stage"] == "photo" else "sensor_psnr"
            values.append((y.cpu(), score(r["stage"], y, batch)[key].cpu()))
        outputs.append(values)
        del model
    rows = []
    for r, (a, am), (b, bm) in zip(selected, *outputs, strict=True):
        valid = am.isfinite() & bm.isfinite()
        rows.append(
            {
                "stage": r["stage"],
                "input_sha256": r["arrays"]["sha256"],
                "max_rgb": float((a - b).abs().max()),
                "mean_rgb": float((a - b).abs().mean()),
                "max_score_delta_db": float((am[valid] - bm[valid]).abs().max()),
            }
        )
    dest.write_text(
        json.dumps(
            {
                "checkpoint_sha256": ck,
                "flow_sha256": sha(component) if component else None,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--flow", type=Path)
    a = p.parse_args()
    with torch.inference_mode(), ieee_fp32():
        probe(a.checkpoint, a.output, a.flow)
