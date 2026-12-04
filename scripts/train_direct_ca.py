"""Train a standalone CFA-to-RGB network using fresh physical observations on every pass."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from prepare_ca_scenes import digest
from safetensors.torch import save_file

from demosaic import ca_direct, ca_network, ca_optics
from demosaic.ca_direct import DirectCA
from demosaic.ca_optics import observe


def objective(pred, target, wb):
    # Match continuous radiance and its derivatives wherever there is a target.
    # The same loss covers colored edges, smooth surfaces, noise and texture.
    truth = target[:, :, 8:-8, 8:-8]
    pred = pred[:, :, 8:-8, 8:-8]
    delta = ((pred * wb[:, :, None, None]).clamp_min(0) + 0.0001).sqrt() - (
        truth * wb[:, :, None, None] + 0.0001
    ).sqrt()
    robust = (delta.square() + 1e-6).sqrt().mean()
    gradient = delta.diff(dim=-1).abs().mean() + delta.diff(dim=-2).abs().mean()
    return robust + 0.18 * gradient + 0.12 * (pred - truth).abs().mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", default=12, type=int)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    indices = [json.loads((bank / "bank.json").read_text()) for bank in args.banks]
    bank_hashes = [digest(b / "bank.json") for b in args.banks]
    if len({r["manifest_sha256"] for r in indices}) != 1 or any(
        r["photo_sources"] != 90778 for r in indices
    ):
        raise ValueError("Incomplete or incompatible training banks")
    recipe = {
        "epochs": args.epochs,
        "banks": bank_hashes,
        "batch_size": 32,
        "seed": 503198,
        "code": {
            Path(p).name: digest(p)
            for p in (__file__, ca_direct.__file__, ca_network.__file__, ca_optics.__file__)
        },
    }
    torch.set_num_threads(2)
    torch.manual_seed(recipe["seed"])
    torch.set_float32_matmul_precision("high")
    model = DirectCA().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    params, averaged = list(model.parameters()), list(ema.parameters())
    opt = torch.optim.AdamW(params, lr=0.0008, weight_decay=0.0001, fused=True)
    step = examples = next_shard = 0
    elapsed = 0.0
    log = []
    state = out / "resume.pt"
    if state.exists():
        prev = torch.load(state, map_location="cuda", weights_only=True)
        if prev["recipe"] != recipe:
            raise ValueError("Checkpoint recipe differs")
        model.load_state_dict(prev["model"])
        ema.load_state_dict(prev["ema"])
        opt.load_state_dict(prev["opt"])
        step, examples, next_shard, elapsed, log = (
            prev[k] for k in ("step", "examples", "next_shard", "elapsed", "log")
        )
    started = time.monotonic()
    total = sum(len(indices[e % len(indices)]["shards"]) for e in range(args.epochs))
    absolute = 0
    verified = set()
    for epoch in range(args.epochs):
        bank_idx = epoch % len(indices)
        root = args.banks[bank_idx]
        refs = indices[bank_idx]["shards"]
        for i in np.random.default_rng(2217 + epoch).permutation(len(refs)):
            absolute += 1
            if absolute <= next_shard:
                continue
            ref = refs[i]
            path = root / ref["file"]
            if path not in verified:
                if digest(path) != ref["sha256"]:
                    raise ValueError(f"Canvas shard changed {path}")
                verified.add(path)
            gen = torch.Generator(device="cuda").manual_seed(91821 + absolute)
            canvas = torch.from_numpy(np.load(path)).cuda().to(torch.int32)
            ids = torch.randperm(len(canvas), device="cuda", generator=gen)
            progress = (absolute - 1) / total
            lr = (0.000045 + 0.00072 * (1 + math.cos(math.pi * progress)) * 0.5) * min(
                1, absolute / 30
            )
            opt.param_groups[0]["lr"] = lr
            for ix in ids.split(32):
                # Rotate the pristine radiance field before drawing Bayer phase, lens and noise.
                scene = canvas[ix]
                if absolute % 2:
                    scene = scene.flip((2,))
                scene = torch.rot90(scene, absolute // 2 % 4, (1, 2))
                raw, maps, colors, wb, shot, read, gt = observe(scene, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(raw, maps, colors, wb, shot, read)
                loss = objective(pred, gt, wb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                torch._foreach_lerp_(
                    averaged, [p.detach() for p in params], max(0.003, 1 / (step + 1))
                )
                step += 1
                examples += len(ix)
            if absolute % 32 == 0 or absolute == total:
                scalar = float(loss.detach())
                if not math.isfinite(scalar):
                    raise ValueError("Nonfinite training loss")
                entry = {
                    "epoch": epoch + 1,
                    "shard": absolute,
                    "step": step,
                    "examples": examples,
                    "loss": scalar,
                    "seconds": elapsed + time.monotonic() - started,
                }
                log.append(entry)
                torch.save(
                    {
                        "recipe": recipe,
                        "model": model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step,
                        "examples": examples,
                        "next_shard": absolute,
                        "elapsed": entry["seconds"],
                        "log": log,
                    },
                    state.with_suffix(".tmp"),
                )
                os.replace(state.with_suffix(".tmp"), state)
                print(json.dumps(entry), flush=True)
    path = out / "ca-direct-v1.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()},
        path,
        metadata={"architecture": "DirectCA", "weights": "EMA", "step": str(step)},
    )
    report = {
        "experiment": "direct-ca-v1",
        "parent": "random initialization",
        "weights": "EMA",
        "checkpoint_sha256": digest(path),
        "recipe": recipe,
        "updates": step,
        "examples": examples,
        "training_seconds": elapsed + time.monotonic() - started,
        "per_epoch": {
            "photos": indices[0]["photo_sources"],
            "procedural": indices[0]["procedural_sources"],
        },
        "log": log,
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
