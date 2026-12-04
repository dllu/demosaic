"""Train directional evidence on detector interventions, then fit the joint calibrated inverse."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from spectral_interventions import intervention
from torch.nn import functional as F
from train_spectral_ca import PROFILES
from train_supported_ca import natural_batch, sha

from demosaic.ca_direct import load_direct
from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.color import render
from demosaic.paired_training import PairedDataset
from demosaic.release_models import DIRECT_CA_SHA256, MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral
from demosaic.spectral_support import CalibratedDetailReadout


def train_intervention(model, scenes, gen, noise, size):
    raw, colors, wb, mat, target, inside = intervention(scenes, size, gen, noise)
    shot, read = noise
    model.set_noise(shot, read)
    plain, sharp = model.measurements.split_aligned(
        raw,
        raw,
        colors,
        None,
        raw.new_tensor(shot).reshape(1, 1, 1, 1),
        raw.new_tensor(read).reshape(1, 1, 1, 1),
    )
    # A detached denoiser supplies its actual contribution to the clean target.
    # All three directional support predictions receive the error of the final sum.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = model.backbone(plain, raw.clamp_min(0) * shot + read, colors, wb, mat)
    pred = base.float() + model.transfer_gain * sharp
    control, active = pred.chunk(2)
    before, after = target.chunk(2)
    change = after - before
    error = (active - control) - change
    hp = error - F.avg_pool2d(error, 11, 1, 5, count_include_pad=False)
    energy = F.avg_pool2d(change.square(), 5, 1, 2, count_include_pad=False)
    crop = (..., slice(10, -10), slice(10, -10))
    weight = 1 + 4 * (1 - inside)
    # Normalize each independent intervention by its injected signal. Whole-image
    # MSE alone would mostly reward suppressing both the real and the false wires.
    power = (energy[crop] * inside[crop]).sum((1, 2, 3)) / (
        3 * inside[crop].sum((1, 2, 3))
    ).clamp_min(1)
    err = (hp[crop].square() * weight[crop]).mean((1, 2, 3))
    fidelity = (active[crop] - after[crop]).square().mean((1, 2, 3))
    return ((err + 0.20 * fidelity) / (power + (2e-4) ** 2)).mean(), len(raw)


def per_example_mse(prediction, target, mask):
    difference = (prediction - target).square()
    if mask is None:
        return difference.mean((1, 2, 3))
    return (difference * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=6800)
    parser.add_argument("--support-steps", type=int, default=1400)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = 613927
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    parent = Path("src/demosaic/weights/spectral-ca-context.safetensors")
    model, _ = build_spectral(parent)
    quality, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    model.paired_views = False
    model.measurements.directional_support = True
    model.direct_inverse, direct_sha = load_direct(checkpoint_path("direct-ca"), "cuda")
    if direct_sha != DIRECT_CA_SHA256:
        raise ValueError("Wrong Direct CA endpoint")
    model.detail_readout = CalibratedDetailReadout().cuda()
    model.requires_grad_(False)
    support = model.measurements.support
    cnn = model.backbone.pretrained_rgb.network
    groups = [
        (dict(support.named_parameters(prefix="measurements.support")), 0.00027),
        (dict(model.detail_readout.named_parameters(prefix="detail_readout")), 0.0007),
        (dict(model.sensor_readout.named_parameters(prefix="sensor_readout")), 0.00018),
        (
            {
                **{
                    "decoder." + k: v
                    for k, v in cnn.m_up1.named_parameters()
                    if k.startswith(("3.", "4."))
                },
                "tail.weight": cnn.m_tail.weight,
            },
            1.8e-6,
        ),
    ]
    parameters = {k: v for group, _ in groups for k, v in group.items()}
    for v in parameters.values():
        v.requires_grad_(True)
    ema = {k: v.detach().clone() for k, v in parameters.items()}
    opt = torch.optim.AdamW(
        [{"params": list(g.values()), "lr": lr} for g, lr in groups], weight_decay=1e-5
    )
    bank = Path(".cache/ca-direct-v1/bank1")
    inventory = json.loads((bank / "bank.json").read_text())
    pairs = Path(
        ".cache/current-quality-20261023-v1/paired-reference-outliers-v1/work/cleaned-train32-v1/manifest.json"
    )
    dataset = PairedDataset(pairs, patch_size=128, seed=95183)
    pair_groups = {}
    for j in range(2048):
        ex = dataset[j]
        pair_groups.setdefault((float(ex["shot"]), float(ex["read"])), []).append(ex)
    pool = list(pair_groups.items())
    config = {
        "parent_component_sha256": sha(parent),
        "parent": MODES["quality"].sha256,
        "direct_inverse_sha256": direct_sha,
        "seed": seed,
        "steps": args.steps,
        "support_steps": args.support_steps,
        "bank_sha256": sha(bank / "bank.json"),
        "pairs_sha256": sha(pairs),
        "sources": {
            str(p): sha(p)
            for p in [
                Path(__file__),
                Path("scripts/spectral_interventions.py"),
                Path("scripts/train_supported_ca.py"),
                Path("src/demosaic/spectral_ca.py"),
                Path("src/demosaic/spectral_support.py"),
                Path("src/demosaic/ca_optics.py"),
            ]
        },
    }
    resume = args.out / "resume.pt"
    start = 0
    elapsed = 0.0
    counts = {}
    history = []
    if resume.is_file():
        state = torch.load(resume, map_location="cuda", weights_only=True)
        if state["config"] != config:
            raise ValueError("Training source or observations changed")
        for k, v in parameters.items():
            v.data.copy_(state["raw"][k])
        ema = state["ema"]
        opt.load_state_dict(state["optimizer"])
        start, elapsed, counts, history = (
            state["step"],
            state["elapsed"],
            state["counts"],
            state["history"],
        )
    current = None
    tick = time.monotonic()

    def save(step):
        path = resume.with_suffix(".pending")
        torch.save(
            {
                "config": config,
                "step": step,
                "elapsed": elapsed + time.monotonic() - tick,
                "counts": counts,
                "history": history,
                "raw": {k: v.detach() for k, v in parameters.items()},
                "ema": ema,
                "optimizer": opt.state_dict(),
            },
            path,
        )
        os.replace(path, resume)

    domains = (
        "native",
        "paired",
        "optical",
        "native",
        "paired",
        "native",
        "optical",
        "paired",
        "native",
        "wire",
    )
    print("starting", start, "of", args.steps, flush=True)
    for i in range(start, args.steps):
        rng = np.random.default_rng(seed + i)
        gen = torch.Generator(device="cuda").manual_seed(seed + i)
        shot, read = PROFILES[rng.integers(len(PROFILES))]
        domain = (
            "intervention"
            if i < args.support_steps
            else domains[(i - args.support_steps) % len(domains)]
        )
        shard = inventory["shards"][
            int(np.random.default_rng(seed + i // 16).integers(len(inventory["shards"])))
        ]
        path = bank / shard["file"]
        if current != path:
            if sha(path) != shard["sha256"]:
                raise ValueError("Changed training bank")
            current = path
            images = np.load(path, mmap_mode="r")
        n = 3 if domain == "intervention" else 9
        scenes = (
            torch.from_numpy(np.array(images[rng.choice(len(images), n, replace=False)], copy=True))
            .cuda()
            .int()
        )
        mask = maps = None
        if domain == "intervention":
            support.requires_grad_(True)
            loss, n = train_intervention(
                model, scenes, gen, PROFILES[4 + i % 4], 256 if i % 4 else 352
            )
        else:
            # Every twelfth update outside warmup can adapt the gate to actual
            # photographic reconstruction error, including measured camera pairs.
            support.requires_grad_(i % 12 == 0)
            if domain == "native":
                x, c, wb, mat, target = natural_batch(scenes, seed + i, (shot, read))
            elif domain == "paired":
                (shot, read), ex = pool[rng.integers(len(pool))]
                sel = rng.choice(len(ex), 6)
                x, c, wb, mat, target, mask = [
                    torch.stack([ex[j][k] for j in sel]).cuda()
                    for k in ("packed", "colors", "wb", "matrix", "sensor_reference", "sensor_mask")
                ]
            elif domain == "wire":
                shot, read = PROFILES[4 + i % 4]
                x, c, wb, mat, target, _ = intervention(scenes[:2], 192, gen, (shot, read))
            else:
                meta = {}
                raw, maps, c, wb, _, _, target = observe(
                    scenes,
                    gen,
                    64,
                    metadata=meta,
                    noise_profile=(shot, read),
                    target_sigma_subtract=0.45,
                    target_headroom=True,
                    exposure_stops=(-3, 2),
                )
                mat = meta["camera_inverse"].inverse()
                x = pack(raw[:, None])
            model.set_noise(shot, read)
            var = x.clamp_min(0) * shot + read
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, var, c, wb, mat, lens_offsets=maps)
            n = len(x)
            cut = (..., slice(12, -12), slice(12, -12))
            if domain in ("native", "paired"):
                quality.set_noise(shot, read)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    q = quality(x, var, c, wb, mat)
                    ix = [0, 2, 1, 3]
                    qt = quality(
                        x[:, ix].transpose(-1, -2).contiguous(),
                        var[:, ix].transpose(-1, -2).contiguous(),
                        c[:, ix],
                        wb,
                        mat,
                    ).transpose(-1, -2)
                if domain == "native":
                    pred, target, q, qt = [render(t, wb, mat) for t in (pred, target, q, qt)]

                valid = None if mask is None else mask[cut]
                base = per_example_mse(q[cut], target[cut], valid).detach()
                mentor = 0.5 * (q + qt)
                loss = (
                    (
                        (
                            per_example_mse(pred[cut], target[cut], valid)
                            + 0.35 * per_example_mse(pred[cut], mentor[cut], valid)
                        )
                        / (base + 2e-9)
                    )
                    .clamp_max(100)
                    .log1p()
                    .mean()
                )
            else:
                diff = (pred - target)[cut]
                display = (render(pred, wb, mat) - render(target, wb, mat))[cut]
                full = (diff.square().mean((1, 2, 3)) + 2e-9).log().mean()
                srgb = (display.square().mean((1, 2, 3)) + 1e-8).log().mean()
                grad = (
                    sum(
                        (diff.diff(dim=k).square().mean((1, 2, 3)) + 2e-9).log().mean()
                        for k in (-1, -2)
                    )
                    * 0.5
                )
                loss = 0.30 * full + 0.50 * srgb + 0.20 * grad
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 3)
        frac = max(0, i - args.support_steps) / max(args.steps - args.support_steps, 1)
        for j, (_, lr) in enumerate(groups):
            opt.param_groups[j]["lr"] = lr * (0.15 + 0.85 * (1 + math.cos(math.pi * frac)) * 0.5)
            if j == 0 and i >= args.support_steps:
                opt.param_groups[j]["lr"] *= 0.20
        opt.step()
        counts[domain] = counts.get(domain, 0) + n
        with torch.no_grad():
            for k, v in parameters.items():
                ema[k].lerp_(v, max(0.008, 1 / (i + 1)))
            if i + 1 == args.support_steps:
                for k, v in groups[0][0].items():
                    v.copy_(ema[k])
        if (i + 1) % 100 == 0 or i + 1 == args.steps:
            history.append(
                {
                    "step": i + 1,
                    "domain": domain,
                    "loss": loss.item(),
                    "seconds": elapsed + time.monotonic() - tick,
                }
            )
            print(history[-1], flush=True)
            save(i + 1)
    data = load_file(parent)
    data.update({k: v.cpu().contiguous() for k, v in ema.items()})
    path = args.out / "spectral-ca-directional.safetensors"
    save_file(
        data,
        path,
        metadata={
            "weights": "EMA",
            "step": str(args.steps),
            "parent": MODES["quality"].sha256,
            "direct_inverse_sha256": direct_sha,
            "support_model": "spatial-v3",
            "backbone_views": "1",
            "color_estimator": "measured",
        },
    )
    config.update(
        experiment="spectral-ca-directional-v4",
        weights="EMA",
        updates=args.steps,
        domain_examples=counts,
        examples=sum(counts.values()),
        training_seconds=elapsed + time.monotonic() - tick,
        checkpoint_sha256=sha(path),
        history=history,
    )
    (args.out / "training.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
