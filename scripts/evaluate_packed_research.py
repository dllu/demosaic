"""Score fixed primary panels and LineSet37, with checkpoint and input bindings."""

import argparse
import gzip
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from collect_scene_primary import numbers
from collect_scene_primary_compact import metric_rows_for, score
from PIL import Image

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.color import render, srgb_to_linear
from demosaic.inference import load_checkpoint
from demosaic.losses import psnr
from demosaic.precision import ieee_fp32

CANONICAL = Path(".cache/experiments/scene-primary-canonical-inputs-v1/full/result.json")
INDEX_SHA = "64cacba459e09a90eb2727bf85b876f295ab21e13135585cbc501cc7738e3b09"
ARGUMENTS = ("packed", "variance", "colors", "wb", "matrix")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _primary_batch(model, record, *, device="cuda"):
    stage, context = record["stage"], record["context"]
    source = record["arrays"]
    with np.load(source["path"]) as items:
        batch = {k: torch.from_numpy(items[k]).to(device) for k in items.files}
    noise = context["condition" if stage == "photo" else "noise"]
    model.set_noise(noise["shot"], noise["read"])
    value = model(*[batch[k] for k in ARGUMENTS])
    metrics = numbers({k: v.cpu().tolist() for k, v in score(stage, value, batch).items()})
    return [
        dict(stage=stage, input_sha256=source["sha256"], **row)
        for row in metric_rows_for(record, "candidate", metrics)
        if row.get("kind") != "synthetic"
    ]


def primary(model, out, *, cache=None):
    if sha(CANONICAL) != INDEX_SHA:
        raise ValueError("Fixed evaluation inventory hash mismatch")
    records = json.loads(CANONICAL.read_text())["records"]
    scores = defaultdict(lambda: defaultdict(list))
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    saved = out / "primary-rows.jsonl.gz"
    with tempfile.TemporaryDirectory(dir=out, prefix=".primary-") as directory:
        staging = Path(directory)
        with gzip.open(staging / "primary-rows.jsonl.tmp", "wt") as f:
            for index, record in enumerate(records):
                source = record["arrays"]
                if sha(source["path"]) != source["sha256"]:
                    raise ValueError("Observation hash mismatch")
                slot = cache / f"{index:05d}.json" if cache is not None else None
                if slot is not None and slot.exists():
                    cached = json.loads(slot.read_text())
                    if cached["input"] != source["sha256"]:
                        raise ValueError("Cached primary measurement refers to another input")
                    rows = cached["rows"]
                else:
                    rows = _primary_batch(model, record)
                    if slot is not None:
                        # Publish within the cache filesystem so concurrent readers see
                        # either the previous complete batch or the new complete batch.
                        with tempfile.TemporaryDirectory(dir=slot.parent, prefix=".batch-") as temp:
                            pending = Path(temp) / "rows.json"
                            pending.write_text(
                                json.dumps({"input": source["sha256"], "rows": rows}, allow_nan=False)
                            )
                            pending.replace(slot)
                for row in rows:
                    stage = row["stage"]
                    metric = row["metrics"]["srgb_psnr" if stage == "photo" else "sensor_psnr"]
                    scores[stage][
                        row["id"] if stage == "photo" else (row["scene"], row["pair"])
                    ].append(metric)
                    f.write(json.dumps(row) + "\n")
        expected = {"photo": (427, 28), "known": (8, 9), "unseen": (10, 9)}
        for stage, (n, observations) in expected.items():
            if len(scores[stage]) != n or any(
                len(rows) != observations for rows in scores[stage].values()
            ):
                raise ValueError(f"Incomplete canonical {stage} panel")
        (staging / "primary-rows.jsonl.tmp").replace(saved)
    return {
        "canonical_sha256": INDEX_SHA,
        "observations_sha256": sha(saved),
        "means": {
            stage: float(
                np.mean([np.mean([x for x in items if x is not None]) for items in rows.values()])
            )
            for stage, rows in scores.items()
        },
        "counts": {stage: sum(map(len, rows.values())) for stage, rows in scores.items()},
    }


def lineset(model, directory):
    paths = sorted(directory.glob("img_*.png"))
    catalogue = json.loads(Path("configs/lineset37-evaluation.json").read_text())
    if {p.name: sha(p) for p in paths} != catalogue["files"]:
        raise ValueError("LineSet37 image bytes differ from the pinned official evaluation set")
    if len(paths) != 37:
        raise ValueError("Expected all 37 official LineSet37 patterns")
    wb, matrix = (
        torch.ones(4, 3, device="cuda"),
        torch.eye(3, device="cuda")[None].expand(4, -1, -1),
    )
    colors = torch.stack([color_indices(pattern, device="cuda") for pattern in PATTERNS])
    rows = []
    for p in paths:
        data = np.asarray(Image.open(p).convert("RGB"))
        clean = (
            srgb_to_linear(torch.from_numpy(data.copy()).cuda().float() / 255)
            .permute(2, 0, 1)[None]
            .expand(4, -1, -1, -1)
        )
        raw = (mosaic(clean, colors) * 65535).round() / 65535
        model.set_noise(0.0, 0.0)
        pred = model(raw, torch.zeros_like(raw), colors, wb, matrix)
        rgb, truth = [render(x, wb, matrix)[..., 8:-8, 8:-8] for x in (pred, clean)]
        diff = rgb - truth
        chroma = (diff - diff.mean(1, keepdim=True)).abs().flatten(1).mean(1)
        rows.append(
            {
                "file": p.name,
                "sha256": sha(p),
                "psnr": psnr(rgb, truth).tolist(),
                "false_chroma_mae": chroma.tolist(),
            }
        )
    return {
        "source": "VelvetReverie/DFENet-demosaicking",
        "revision": "6a3c3c530ad4e421d0d878539c5c90eb1e10f98e",
        "policy": "Native sRGB inputs linearized, ADC16 only, 4 CFA patterns, 8px border, display sRGB. Project protocol.",
        "patterns": list(PATTERNS),
        "rows": rows,
        "mean_psnr": float(np.mean([r["psnr"] for r in rows])),
        "mean_false_chroma": float(np.mean([r["false_chroma_mae"] for r in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--flow",
        type=Path,
        help="Compose this exact EMA flow with its packed parent, two full-strength Euler steps",
    )
    parser.add_argument(
        "--panels", nargs="+", choices=["lineset", "primary"], default=["lineset", "primary"]
    )
    parser.add_argument(
        "--lineset", type=Path, default=Path(".cache/unfolded-research/DFENet/LineSet37")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, state = load_checkpoint(args.checkpoint, "cuda")
    model.eval().to(memory_format=torch.channels_last)
    binding = {
        "path": str(args.checkpoint.resolve()),
        "sha256": state["loaded_sha256"],
        "step": state.get("step"),
        "weights": "EMA" if "ema" in state else "raw",
    }
    del state
    if args.flow:
        from demosaic.unfolded_flow import attach_flow

        attach_flow(model, binding["sha256"], args.flow, alpha=1.0, steps=2)
        binding["component"] = {
            "path": str(args.flow.resolve()),
            "sha256": sha(args.flow),
            "steps": 2,
            "alpha": 1,
            "weights": "EMA",
        }
    with torch.inference_mode(), ieee_fp32():
        for panel in args.panels:
            start = time.monotonic()
            result = (
                primary(model, args.out) if panel == "primary" else lineset(model, args.lineset)
            )
            result.update(
                checkpoint=binding, seconds=time.monotonic() - start, precision="CUDA IEEE FP32"
            )
            (args.out / (panel + ".json")).write_text(json.dumps(result, indent=2) + "\n")
            print(panel, result.get("means", result.get("mean_psnr")), flush=True)


if __name__ == "__main__":
    main()
