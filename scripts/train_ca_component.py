"""Train a geometry-conditioned inverse on complete, source-bound CA corpus epochs."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from demosaic.ca_data import conditioning_maps
from demosaic.ca_network import CalibratedReconstruction
from demosaic.formats import bayer_phases
from demosaic.lateral_ca import RadialCA


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensors(shard):
    with np.load(shard, allow_pickle=False) as data:
        raw = torch.from_numpy(data["raw"])
        target = torch.from_numpy(data["target"])
        rows = json.loads(str(data["rows"]))
    maps = np.stack(
        [
            conditioning_maps(
                RadialCA(**r["profile"]), r["origin_xy"], r["sensor_hw"], raw.shape[-1]
            )
            for r in rows
        ]
    )
    cams = [r["camera"] for r in rows]
    return [
        v.cuda()
        for v in (
            raw,
            torch.from_numpy(maps),
            torch.tensor([bayer_phases(c["pattern"]) for c in cams]),
            torch.tensor([c["wb"] for c in cams]),
            torch.tensor([c["shot"] for c in cams]),
            torch.tensor([c["read"] for c in cams]),
            target,
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    binding = sha(args.data / "epoch.json")
    receipt = json.loads((args.data / "epoch.json").read_text())
    refs = receipt["shards"]
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(9571)
    torch.set_float32_matmul_precision("high")
    model = CalibratedReconstruction().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001, fused=True)
    state = args.run / "resume.pt"
    start_shard = step = examples = 0
    seconds = 0.0
    if state.exists():
        prev = torch.load(state, map_location="cuda", weights_only=True)
        if prev["binding"] != binding or prev["epochs"] != args.epochs:
            raise ValueError("Resume dataset or budget differs")
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        start_shard, step, examples, seconds = (
            prev[k] for k in ("next_shard", "step", "examples", "seconds")
        )
    count = len(refs)
    started = time.perf_counter()
    for epoch in range(args.epochs):
        order = np.random.default_rng(814 + epoch).permutation(count)
        for number, idx in enumerate(order):
            absolute = epoch * count + number
            if absolute < start_shard:
                continue
            ref = refs[idx]
            file = args.data / ref["file"]
            if sha(file) != ref["sha256"]:
                raise ValueError(f"Training shard changed: {file}")
            raw, maps, colors, wb, shot, read, gt = tensors(file)
            indices = np.random.default_rng(1951 + absolute).permutation(len(raw))
            for ids in np.array_split(indices, math.ceil(len(indices) / 32)):
                opt.param_groups[0]["lr"] = (
                    0.00009
                    + 0.0007 * (1 + math.cos(math.pi * absolute / (count * args.epochs))) / 2
                )
                ix = torch.as_tensor(ids, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(raw[ix], maps[ix], colors[ix], wb[ix], shot[ix], read[ix])
                # Exclude context padding. Companded radiance preserves shadow
                # sensitivity while a gradient term rewards measured fine texture.
                p = (pred[:, :, 5:-5, 5:-5].clamp_min(0) * wb[ix, :, None, None] + 0.0001).sqrt()
                t = (gt[ix, :, 5:-5, 5:-5].clamp_min(0) * wb[ix, :, None, None] + 0.0001).sqrt()
                error = p - t
                loss = (error.square() + 1e-6).sqrt().mean()
                loss += 0.3 * (error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean())
                high = F.max_pool2d(t, 3, 1, 1)
                low = -F.max_pool2d(-t, 3, 1, 1)
                loss += 0.25 * ((p - high).relu() + (low - p).relu()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
                examples += len(ids)
            if (absolute + 1) % 12 == 0 or absolute + 1 == count * args.epochs:
                elapsed = seconds + time.perf_counter() - started
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "binding": binding,
                    "next_shard": absolute + 1,
                    "step": step,
                    "examples": examples,
                    "epochs": args.epochs,
                    "seconds": elapsed,
                }
                torch.save(checkpoint, state.with_suffix(".tmp"))
                os.replace(state.with_suffix(".tmp"), state)
                print(step, examples, float(loss.detach()), round(elapsed, 1), flush=True)
    weights = args.run / "ca.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, weights)
    report = {
        "experiment": "ca-corpus-joint-v1",
        "parent": "new CFA component, random initialization",
        "dataset_sha256": binding,
        "distinct_sources": receipt["distinct_sources"],
        "epochs": args.epochs,
        "updates": step,
        "examples": examples,
        "training_seconds": seconds + time.perf_counter() - started,
        "weights": "raw",
        "checkpoint_sha256": sha(weights),
        "recipe_sha256": sha(__file__),
    }
    (args.run / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
