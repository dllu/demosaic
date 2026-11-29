"""Export multiple camera RAWs with one loaded Corpus checkpoint and FP16 TensorRT profile."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from demosaic.cfa import color_indices
from demosaic.experiments.artifacts import write_json
from demosaic.fast_scene import restore_fast_scene
from demosaic.inference import load_checkpoint
from demosaic.io import read_raw, write_rgb16
from demosaic.safety import writable_path
from demosaic.trt_inference import prepare_tensorrt


def read_jobs(manifest, checkpoint):
    rows = json.loads(manifest.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply a nonempty JSON list of camera RAW jobs")
    jobs = []
    sources = {manifest.resolve(), checkpoint.resolve()}
    outputs = set()
    for row in rows:
        source = Path(row["input"]).expanduser().resolve(strict=True)
        output = writable_path(row["output"])
        if output.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError("Batch output must be a TIFF")
        shot, read = float(row["shot"]), float(row["read"])
        if not all(math.isfinite(x) and x >= 0 for x in (shot, read)):
            raise ValueError("Shot and read must be finite nonnegative coefficients")
        sources.add(source)
        destinations = {output, writable_path(output.with_suffix(".json"))}
        if destinations & outputs:
            raise ValueError("Batch jobs must have distinct TIFF and sidecar paths")
        outputs.update(destinations)
        jobs.append((source, output, shot, read))
    if outputs & sources:
        raise ValueError("Batch outputs must not overwrite a source, manifest or checkpoint")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "manifest", type=Path, help="JSON list with input, output, shot and read per RAW"
    )
    parser.add_argument("--tensorrt-cache", type=Path, required=True)
    args = parser.parse_args()
    jobs = read_jobs(args.manifest, args.checkpoint)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model, state = load_checkpoint(
        args.checkpoint, "cuda", tiled_inference=True, defer_frozen_dino=True
    )
    profile = {"tile": 1152, "batch_size": 1, "precision": "float16"}
    prepare_tensorrt(
        model, state, args.tensorrt_cache, **profile, fp16_encoder=True, adaptive_preview=True
    )
    for source, output, shot, read in jobs:
        start = time.perf_counter()
        raw, md = read_raw(source)
        rgb, stats = restore_fast_scene(
            model,
            raw,
            color_indices(md.pattern),
            shot=shot,
            read=read,
            device="cuda",
            wb=md.white_balance,
            matrix=md.camera_to_srgb,
            overlap=64,
            fused_vst=True,
            **profile,
        )
        write_rgb16(output, rgb.permute(1, 2, 0).numpy(), metadata=md, flip=md.flip)
        write_json(
            output.with_suffix(".json"),
            {
                "input": str(source),
                "raw_metadata": asdict(md),
                "checkpoint": str(args.checkpoint),
                "checkpoint_sha256": state["loaded_sha256"],
                "step": state.get("step"),
                "shot": shot,
                "read": read,
                "pattern": md.pattern,
                "linear_headroom": 1.0,
                "model_config": model.config.to_dict(),
                **stats,
            },
            replace=True,
        )
        print(
            json.dumps(
                {
                    "output": str(output),
                    "seconds_including_decode_and_writes": time.perf_counter() - start,
                }
            ),
            flush=True,
        )
        del rgb, raw


if __name__ == "__main__":
    main()
