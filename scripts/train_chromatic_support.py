"""Train per-color, one-sided evidence for directional optical detail on paired interventions."""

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

from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.color import render
from demosaic.release_models import DIRECT_CA_SHA256, MODES
from demosaic.spectral_ca import build_spectral
from demosaic.spectral_support import ChromaticSpectralSupport


def intervention_loss(model, scenes, size, gen, noise):
    raw, colors, wb, mat, target, inside = intervention(
        scenes, size, gen, noise, independent_color=True
    )
    shot, read = noise
    model.set_noise(shot, read)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(raw, raw.clamp_min(0) * shot + read, colors, wb, mat)
    control, active = prediction.float().chunk(2)
    before, after = target.chunk(2)
    change = after - before
    delta = active - control
    err = delta - change
    hp = err - F.avg_pool2d(err, 11, 1, 5, count_include_pad=False)
    inside = inside.float()
    # Every zone contributes its own mean. This prevents a large correct blank
    # exterior diluting a short continuation in the first few pixels after an edge.
    nearby = F.max_pool2d(inside, 41, 1, 20)
    outside = 1 - inside
    zones = (inside, outside * nearby, outside * (1 - nearby))
    crop = (..., slice(12, -12), slice(12, -12))
    power = (change[crop].square() * inside[crop]).sum((1, 2, 3)) / (
        3 * inside[crop].sum((1, 2, 3))
    ).clamp_min(1)
    risk = torch.zeros_like(power)
    for zone, weight in zip(zones, (1.0, 2.0, 0.25)):
        energy = (hp[crop].square() * zone[crop]).sum((1, 2, 3))
        risk += weight * energy / (3 * zone[crop].sum((1, 2, 3))).clamp_min(1)
    fidelity = (active[crop] - after[crop]).square().mean((1, 2, 3))
    return ((risk + 0.12 * fidelity) / (power + (3e-4) ** 2)).log1p().mean(), len(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--support-steps", type=int, default=2400)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = 829107
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    weights_dir = Path("src/demosaic/weights")
    parent = weights_dir / "spectral-ca-directional.safetensors"
    photographic = weights_dir / "spectral-ca-context.safetensors"
    bank = Path(".cache/ca-direct-v1/bank1")
    inventory = json.loads((bank / "bank.json").read_text())
    data = load_file(parent)
    data.update(
        {
            k: v
            for k, v in load_file(photographic).items()
            if k.startswith(("decoder.", "sensor_readout.", "tail."))
        }
    )
    data = {k: v for k, v in data.items() if not k.startswith("measurements.support.")}
    gate = ChromaticSpectralSupport()
    data.update({"measurements.support." + k: v for k, v in gate.state_dict().items()})
    metadata = {
        "step": str(args.steps),
        "weights": "EMA",
        "parent": MODES["quality"].sha256,
        "backbone_views": "2",
        "color_estimator": "measured",
        "support_model": "chromatic-v5",
        "direct_inverse_sha256": DIRECT_CA_SHA256,
    }
    initial = args.out / "initial.safetensors"
    save_file(data, initial, metadata=metadata)
    model, _ = build_spectral(initial)
    model.requires_grad_(False)
    gate = model.measurements.support
    groups = [
        (dict(gate.named_parameters(prefix="measurements.support")), 0.0008),
        (dict(model.detail_readout.named_parameters(prefix="detail_readout")), 0.00012),
    ]
    parameters = {k: v for g, _ in groups for k, v in g.items()}
    for v in parameters.values():
        v.requires_grad_(True)
    ema = {k: v.detach().clone() for k, v in parameters.items()}
    opt = torch.optim.AdamW(
        [{"params": list(g.values()), "lr": lr} for g, lr in groups], weight_decay=1e-5
    )
    config = {
        "parent_component_sha256": sha(parent),
        "photographic_component_sha256": sha(photographic),
        "parent": MODES["quality"].sha256,
        "direct_inverse_sha256": DIRECT_CA_SHA256,
        "seed": seed,
        "steps": args.steps,
        "support_steps": args.support_steps,
        "bank_sha256": sha(bank / "bank.json"),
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
    statefile = args.out / "resume.pt"
    start = 0
    elapsed = 0.0
    counts = {}
    history = []
    if statefile.exists():
        state = torch.load(statefile, map_location="cuda", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume inputs or source changed")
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
    tick = time.monotonic()
    current = None
    for i in range(start, args.steps):
        rng = np.random.default_rng(seed + i)
        gen = torch.Generator(device="cuda").manual_seed(seed + i)
        domain = (
            "intervention"
            if i < args.support_steps
            else ("optical", "native", "intervention", "optical", "native")[i % 5]
        )
        n = 2 if domain == "intervention" else 8
        shard = inventory["shards"][
            int(np.random.default_rng(seed + i // 16).integers(len(inventory["shards"])))
        ]
        path = bank / shard["file"]
        if current != path:
            if sha(path) != shard["sha256"]:
                raise ValueError("Training bank mismatch")
            current = path
            images = np.load(path, mmap_mode="r")
        scenes = (
            torch.from_numpy(np.array(images[rng.choice(len(images), n, replace=False)], copy=True))
            .cuda()
            .int()
        )
        # The backbone stays frozen. Autograd still tracks its response to the
        # proposed sensor residual, so the gate learns the *net* optical change.
        model.paired_views = domain != "intervention" or i % 5 == 0
        if domain == "intervention":
            loss, n = intervention_loss(
                model, scenes, 224 if i % 4 else 320, gen, PROFILES[4 + i % 4]
            )
        else:
            shot, read = PROFILES[rng.integers(len(PROFILES))]
            field = None
            if domain == "native":
                x, c, wb, mat, target = natural_batch(scenes, seed + i, (shot, read))
            else:
                meta = {}
                raw, field, c, wb, _, _, target = observe(
                    scenes,
                    gen,
                    64,
                    metadata=meta,
                    noise_profile=(shot, read),
                    target_sigma_subtract=0.45,
                    target_headroom=True,
                    exposure_stops=(-3, 2),
                )
                x = pack(raw[:, None])
                mat = meta["camera_inverse"].inverse()
            model.set_noise(shot, read)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, x.clamp_min(0) * shot + read, c, wb, mat, lens_offsets=field)
            cut = (..., slice(12, -12), slice(12, -12))
            diff = (pred - target)[cut]
            display = (render(pred, wb, mat) - render(target, wb, mat))[cut]
            loss = (
                0.35 * (diff.square().mean((1, 2, 3)) + 2e-9).log().mean()
                + 0.65 * (display.square().mean((1, 2, 3)) + 1e-8).log().mean()
            )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite risk")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 2)
        for j, (_, lr) in enumerate(groups):
            opt.param_groups[j]["lr"] = lr * (
                0.12 + 0.88 * (1 + math.cos(math.pi * i / args.steps)) * 0.5
            )
        opt.step()
        counts[domain] = counts.get(domain, 0) + n
        with torch.no_grad():
            for k, v in parameters.items():
                ema[k].lerp_(v, max(0.008, 1 / (i + 1)))
        if (i + 1) % 100 == 0 or i + 1 == args.steps:
            duration = elapsed + time.monotonic() - tick
            history.append(
                {"step": i + 1, "domain": domain, "loss": loss.item(), "seconds": duration}
            )
            print(history[-1], flush=True)
            pending = statefile.with_suffix(".pending")
            torch.save(
                {
                    "config": config,
                    "step": i + 1,
                    "elapsed": duration,
                    "counts": counts,
                    "history": history,
                    "raw": {k: v.detach() for k, v in parameters.items()},
                    "ema": ema,
                    "optimizer": opt.state_dict(),
                },
                pending,
            )
            os.replace(pending, statefile)
    data.update({k: v.cpu().contiguous() for k, v in ema.items()})
    final = args.out / "spectral-ca-chromatic.safetensors"
    save_file(data, final, metadata=metadata)
    config.update(
        experiment="spectral-ca-chromatic-v5",
        weights="EMA",
        updates=args.steps,
        domain_examples=counts,
        examples=sum(counts.values()),
        training_seconds=elapsed + time.monotonic() - tick,
        checkpoint_sha256=sha(final),
        history=history,
    )
    (args.out / "training.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
