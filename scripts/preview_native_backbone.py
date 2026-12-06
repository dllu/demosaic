"""Small source-matched learning curve for the native backbone trainers."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from benchmark_sensor_backbones import CALIBRATION, digest
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch

from demosaic.precision import ieee_fp32
from demosaic.unified_backbone import NativeSensorBackbone
from demosaic.unified_inference import load_unified


def selected_records(records):
    # Seven conditions on the same 16 photographs, four Bayer patterns
    # across the four batches. Include one frozen acquisition per camera scene.
    photos = defaultdict(list)
    cameras = {}
    for record in records:
        ctx = record["context"]
        if record["stage"] == "photo":
            if any(k.startswith("synthetic-") for k in ctx["ids"]):
                continue
            photos[(tuple(ctx["ids"]), ctx["pattern"])].append(record)
        else:
            cameras.setdefault((record["stage"], ctx["scene"]), record)
    ids = sorted({key for key, _ in photos})
    selected = np.random.default_rng(317521).choice(len(ids), 4, replace=False)
    result = []
    for i, pattern in zip(selected, ("BGGR", "GRBG", "GBRG", "RGGB"), strict=True):
        group = photos[(ids[i], pattern)]
        if len(group) != 7:
            raise ValueError("Incomplete development group")
        result.extend(group)
    return result + list(cameras.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--zero-head",
        action="store_true",
        help="Measure the common signed-GAT Malvar starting prediction on the same observations",
    )
    a = p.parse_args()
    if digest(CANONICAL) != INDEX_SHA:
        raise ValueError("Canonical observation manifest changed")
    root = Path("docs/results/circular-pupil-576")
    circular = json.loads((root / "primary.json").read_text())
    rows = root / "primary-rows.jsonl.gz"
    if (
        digest(rows) != circular["observations_sha256"]
        or digest(CALIBRATION) != circular["checkpoint"]["sha256"]
    ):
        raise ValueError("Circular-pupil reference mismatch")
    with gzip.open(rows, "rt") as f:
        ref = {(r["input_sha256"], r["id"]): r for r in map(json.loads, f)}
    model, binding, _ = load_unified(a.checkpoint, digest(a.checkpoint), device=a.device)
    if a.zero_head:
        if not isinstance(model, NativeSensorBackbone):
            p.error("The zero-head control requires a native sensor backbone")
        tail = model.backbone.ending if hasattr(model.backbone, "ending") else model.backbone.output
        torch.nn.init.zeros_(tail.weight)
        if tail.bias is not None:
            torch.nn.init.zeros_(tail.bias)
    scores = defaultdict(list)
    observations = []
    with torch.inference_mode(), ieee_fp32():
        for r in selected_records(json.loads(CANONICAL.read_text())["records"]):
            if digest(r["arrays"]["path"]) != r["arrays"]["sha256"]:
                raise ValueError("Changed observation")
            for row in _primary_batch(model, r, device=a.device):
                stage = row["stage"]
                metric = "srgb_psnr" if stage == "photo" else "sensor_psnr"
                ours = row["metrics"][metric]
                parent = ref[(row["input_sha256"], row["id"])]["metrics"][metric]
                cond = row.get("condition", row.get("scene"))
                key = (
                    stage
                    if stage != "photo"
                    else ("ordinary" if cond not in ("highlights", "adc-only") else cond)
                )
                scores[key].append((ours, parent))
                observations.append(
                    {
                        "stage": stage,
                        "condition": cond,
                        "id": row["id"],
                        "input_sha256": row["input_sha256"],
                        "candidate": ours,
                        "circular_pupil": parent,
                    }
                )
    summary = {}
    for k, pairs in scores.items():
        ours, parent = np.mean(pairs, axis=0)
        summary[k] = {
            "observations": len(pairs),
            "candidate": ours,
            "circular_pupil": parent,
            "delta_db": ours - parent,
        }
    result = {
        "checkpoint": binding,
        "reference": circular["checkpoint"],
        "canonical": INDEX_SHA,
        "scope": "16-photo learning-curve subset; one acquisition per known/unseen scene",
        "precision": f"{a.device.upper()} IEEE FP32",
        "intervention": "zero RGB residual head" if a.zero_head else None,
        "evaluator_sha256": digest(__file__),
        "summary": summary,
        "rows": observations,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(a.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
