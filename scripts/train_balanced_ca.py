"""Train the last two decoder blocks with measured CFA supervision and sharp optical targets."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from prepare_ca_scenes import digest
from safetensors.torch import save_file
from torch.nn import functional as F
from train_spectral_ca import PROFILES, textured_scenes

from demosaic import ca_optics, spectral_ca
from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.color import render
from demosaic.paired_training import PairedDataset
from demosaic.release_models import MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path(".cache/ca-direct-v1/bank1"))
    p.add_argument(
        "--paired",
        type=Path,
        default=Path(
            ".cache/current-quality-20261023-v1/paired-reference-outliers-v1/work/cleaned-train32-v1/manifest.json"
        ),
    )
    p.add_argument(
        "--parent", type=Path, default=Path("src/demosaic/weights/spectral-ca-detail.safetensors")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument(
        "--radiance",
        action="store_true",
        help="Continue the balanced decoder with censored highlight loss and native QI sampling",
    )
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    w = args.parent
    model, _ = spectral_ca.build_spectral(w)
    model.measurements.harmonics = True
    bank = json.loads((args.bank / "bank.json").read_text())
    paired = PairedDataset(args.paired, patch_size=96, seed=879245 if args.radiance else 428917)
    # Group prepared samples by measured shot/read so the variance-stabilizer tables are shared.
    pairs = {}
    for i in range(896):
        b = paired[i]
        key = (b["shot"].item(), b["read"].item())
        pairs.setdefault(key, []).append(b)
    pair_list = list(pairs.values())
    print("prepared paired", len(pair_list), time.monotonic() - start, flush=True)
    net = model.backbone.pretrained_rgb.network
    params = dict(model.measurements.named_parameters(prefix="measurements"))
    params["tail.weight"] = net.m_tail.weight
    for name, v in net.m_up1.named_parameters():
        if name.startswith(("3.", "4.")):
            params["decoder." + name] = v
    for v in params.values():
        v.requires_grad_(True)
    ema = {k: v.detach().clone() for k, v in params.items()}
    groups = [
        {"params": list(model.measurements.parameters()), "lr": 1e-4},
        {"params": [net.m_tail.weight], "lr": 2e-5},
        {"params": [v for k, v in params.items() if k.startswith("decoder.")], "lr": 1.5e-5},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=1e-5)
    seed = 758093 if args.radiance else 653189
    recipe = "radiance" if args.radiance else "balanced"
    domains = ("ideal", "paired", "optical", "ideal", "dark", "paired", "optical", "ideal")
    receipt = {
        "parent_component_sha256": digest(w),
        "parent": MODES["quality"].sha256,
        "training_sources": {
            str(f): digest(f)
            for f in [
                Path(__file__),
                Path(spectral_ca.__file__),
                Path(ca_optics.__file__),
                args.bank / "bank.json",
                args.paired,
            ]
        },
        "recipe": recipe,
        "seed": seed,
        "steps": args.steps,
        "paired_unique_samples": 896,
    }
    count = 0
    first = 0
    secs = 0.0
    log = []
    state = args.output / "resume.pt"
    if state.exists():
        s = torch.load(state, map_location="cuda", weights_only=True)
        assert s["recipe"] == receipt
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(s["params"][k])
        ema = s["ema"]
        opt.load_state_dict(s["opt"])
        first = s["step"]
        secs = s["seconds"]
        log = s["log"]
        count = s["count"]
    run = time.monotonic()
    shards = {}
    for i in range(first, args.steps):
        rng = np.random.default_rng(seed + i)
        g = torch.Generator(device="cuda").manual_seed(seed + i)
        domain = domains[i % len(domains)]
        no = PROFILES[(i // 8 * 5 + i % 8) % 8]
        maps = None
        if domain == "paired":
            entries = pair_list[rng.integers(len(pair_list))]
            indices = rng.choice(len(entries), 6, replace=True)
            b = {k: torch.stack([entries[j][k] for j in indices]).cuda() for k in entries[0]}
            a, c, wb, mat, gt = [
                b[k] for k in ("packed", "colors", "wb", "matrix", "sensor_reference")
            ]
            no = (b["shot"][0].item(), b["read"][0].item())
        else:
            # Samples in the second source bank carry independent crop positions and optics.
            shard = bank["shards"][
                int(np.random.default_rng(seed + i // 16).integers(len(bank["shards"])))
            ]
            path = args.bank / shard["file"]
            if str(path) not in shards:
                if digest(path) != shard["sha256"]:
                    raise ValueError("bank shard mismatch")
                shards = {str(path): np.load(path, mmap_mode="r")}
            ar = shards[str(path)]
            ix = rng.choice(len(ar), 10, replace=False)
            scene = torch.from_numpy(np.array(ar[ix], copy=True)).cuda().to(torch.int32)
            size = 64
            if domain == "dark":
                size = 192
                scene = textured_scenes(scene[:4], g, size)
                no = PROFILES[5 + (i // 8) % 3]
                if i // 8 % 3 == 1:
                    # Match slow spatial shading and independent color in dark blank controls.
                    z = torch.nn.functional.avg_pool2d(scene.permute(0, 3, 1, 2).float(), 44, 44)
                    scene = (
                        F.interpolate(
                            z, size=scene.shape[1:3], mode="bilinear", align_corners=False
                        )
                        .permute(0, 2, 3, 1)
                        .contiguous()
                    )
            meta = {}
            raw, maps, c, wb, _, _, gt = observe(
                scene,
                g,
                size,
                metadata=meta,
                noise_profile=no,
                target_sigma_subtract=0.45,
                ideal_lens=domain == "ideal",
                target_headroom=args.radiance,
                native_sampling=args.radiance and domain == "ideal",
                exposure_stops=(-3, 3) if args.radiance and domain != "dark" else (-3, 2),
            )
            a = pack(raw[:, None])
            mat = meta["camera_inverse"].inverse()
            if domain == "ideal":
                maps = None
        model.set_noise(*no)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(a, a.clamp_min(0) * no[0] + no[1], c, wb, mat, lens_offsets=maps)
        pred = pred[:, :, 8:-8, 8:-8]
        gt = gt[:, :, 8:-8, 8:-8]
        e = pred - gt
        if domain == "paired":
            mask = b["sensor_mask"][:, :, 8:-8, 8:-8]
            n = mask.sum((1, 2, 3)).clamp_min(1)
            loss = ((e.square() * mask).sum((1, 2, 3)) / n + 1e-8).log().mean()
        else:
            rendered = render(pred, wb, mat) - render(gt, wb, mat)
            norm2 = rendered.square().mean((1, 2, 3))
            if args.radiance:
                # At a saturated photosite, the observation supplies a lower bound.
                # The display loss still compares the whole color to the scene reference.
                sensor_error = torch.where(gt < 1, e, (pred - 1).clamp_max(0))
            else:
                sensor_error = e
            loss = (
                0.65 * (norm2 + 1.0e-8).log().mean()
                + 0.35 * (sensor_error.square().mean((1, 2, 3)) + 1e-9).log().mean()
            )
            if domain in ("optical", "dark"):
                loss += (
                    0.10
                    * (
                        sensor_error.diff(dim=-1).square().mean((1, 2, 3))
                        + sensor_error.diff(dim=-2).square().mean((1, 2, 3))
                        + 1e-9
                    )
                    .log()
                    .mean()
                )
        if not torch.isfinite(loss):
            raise RuntimeError("NaN")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 5.0)
        for group, lr in zip(groups, (1.0e-4, 2.0e-5, 1.5e-5)):
            group["lr"] = lr * (0.12 + 0.88 * (1 + math.cos(math.pi * i / args.steps)) / 2)
        opt.step()
        count += len(a)
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.values()), list(params.values()), max(0.0075, 1 / (i + 1))
            )
        if (i + 1) % 160 == 0 or i + 1 == args.steps:
            elapsed = secs + time.monotonic() - run
            log.append({"step": i + 1, "examples": count, "loss": loss.item(), "seconds": elapsed})
            torch.save(
                {
                    "recipe": receipt,
                    "step": i + 1,
                    "count": count,
                    "params": {k: v.detach() for k, v in params.items()},
                    "ema": ema,
                    "opt": opt.state_dict(),
                    "seconds": elapsed,
                    "log": log,
                },
                args.output / "pending.pt",
            )
            os.replace(args.output / "pending.pt", state)
            print(log[-1], flush=True)
    out = args.output / f"spectral-ca-{recipe}.safetensors"
    data = {k: v.cpu().contiguous() for k, v in ema.items()}
    data["transfer_gain"] = model.transfer_gain.cpu()
    save_file(
        data,
        out,
        metadata={"weights": "EMA", "step": str(args.steps), "parent": MODES["quality"].sha256},
    )
    receipt.update(
        experiment=f"spectral-ca-{recipe}-v1",
        weights="EMA",
        updates=args.steps,
        examples=count,
        training_seconds=secs + time.monotonic() - run,
        checkpoint_sha256=digest(out),
        log=log,
    )
    (args.output / "training.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
