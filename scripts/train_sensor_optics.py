"""Train a single-view camera-linear inverse on original CFA measurements and PSF-conditioned targets."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from spectral_interventions import intervention
from torch.nn import functional as F
from train_spectral_ca import PROFILES
from train_supported_ca import natural_batch, sha

from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.color import render
from demosaic.sensor_optics import DetectorGrid, OpticalReadout, censored_normal_loss
from demosaic.spectral_ca import build_spectral


def occluding_wire_background(images, generator):
    n, h, w, _ = images.shape
    device = images.device

    def uniform(*shape):
        return torch.rand((n, *shape), device=device, generator=generator)

    y, x = torch.meshgrid(
        torch.arange(h, device=device) / 2, torch.arange(w, device=device) / 2, indexing="ij"
    )
    theta = uniform(1, 1) * math.pi
    masks = []
    for angle in (theta, theta + 0.5 + uniform(1, 1) * 1.9):
        pitch = 3 + uniform(1, 1) * 15
        phase = (
            angle.cos() * x + angle.sin() * y + uniform(1, 1) * 0.0009 * x * y
        ) / pitch + uniform(1, 1)
        d = (phase - phase.round()).abs() * pitch
        masks.append(((0.4 + uniform(1, 1) * 1.5 - d) * 3 + 0.5).clamp(0, 1))
    base = images.float() / 65535
    tint = base.mean((1, 2), keepdim=True) * (0.15 + 1.8 * uniform(1, 1, 3))
    # Each wire occludes the surface behind it. One family can terminate independently.
    normal = uniform(1, 1) * math.pi
    cut = (x - w / 4) * normal.cos() + (y - h / 4) * normal.sin()
    masks[0] = masks[0] * ((cut < 0) | (uniform(1, 1) > 0.55))
    top = ((x // (6 + uniform(1, 1) * 10) + y // (6 + uniform(1, 1) * 10)) % 2)[..., None]
    a, b = [v[..., None] for v in masks]
    tint2 = tint * (0.65 + 0.85 * uniform(1, 1, 3))
    one = base * (1 - a) + a * tint
    two = base * (1 - b) + b * tint2
    return (
        (torch.lerp(one * (1 - b) + b * tint2, two * (1 - a) + a * tint, top) * 65535)
        .round()
        .clamp(0, 65535)
        .int()
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--steps", type=int, default=5400)
    ap.add_argument(
        "--joint",
        action="store_true",
        help="Distill the two-view denoiser and supervise finite wire changes end to end",
    )
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    parent = Path("src/demosaic/weights/spectral-ca-boundary.safetensors")
    if args.joint:
        parent = parent.with_name("spectral-ca-optical.safetensors")
    bank = Path(".cache/ca-direct-v1/bank1")
    spec = json.loads((bank / "bank.json").read_text())
    seed = 429183 if args.joint else 961284
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    with safe_open(parent, framework="pt") as f:
        md = f.metadata().copy()
    weights = load_file(parent)
    md.update(
        step=str(args.steps), backbone_views="1", physics_parent_sha256=sha(parent), weights="EMA"
    )
    if not args.joint:
        weights.update(
            {"optical_readout." + k: v for k, v in OpticalReadout().state_dict().items()}
        )
    initial = out / "initial.safetensors"
    save_file(weights, initial, metadata=md)
    model, _ = build_spectral(initial)
    model.requires_grad_(False)
    named = dict(model.optical_readout.named_parameters(prefix="optical_readout"))
    groups = [(named.copy(), 0.00022 if args.joint else 0.0008)]
    teacher = None
    if args.joint:
        teacher, _ = build_spectral(parent.with_name("spectral-ca-boundary.safetensors"))
        teacher.requires_grad_(False)
        cnn = model.backbone.pretrained_rgb.network
        decoder = {
            "decoder." + k: v for k, v in cnn.m_up1.named_parameters() if k.startswith(("3.", "4."))
        }
        decoder["tail.weight"] = cnn.m_tail.weight
        for group, rate in [
            (decoder, 6e-6),
            (
                dict(model.measurements.optical.named_parameters(prefix="measurements.optical")),
                8e-5,
            ),
            (
                dict(
                    model.measurements.support.learned.named_parameters(
                        prefix="measurements.support.learned"
                    )
                ),
                1.4e-4,
            ),
            (dict(model.detail_readout.named_parameters(prefix="detail_readout")), 1.9e-4),
            (dict(model.sensor_readout.named_parameters(prefix="sensor_readout")), 7e-5),
        ]:
            named.update(group)
            groups.append((group, rate))
    for v in named.values():
        v.requires_grad_(True)
    opt = torch.optim.AdamW(
        [{"params": list(g.values()), "lr": rate} for g, rate in groups], weight_decay=0.0001
    )
    ema = {k: v.detach().clone() for k, v in named.items()}
    config = {
        "seed": seed,
        "joint": args.joint,
        "teacher_sha256": sha(parent.with_name("spectral-ca-boundary.safetensors"))
        if args.joint
        else None,
        "steps": args.steps,
        "bank_sha256": sha(bank / "bank.json"),
        "parent_sha256": sha(parent),
        "sources": {
            p: sha(Path(p))
            for p in (
                __file__,
                "src/demosaic/sensor_optics.py",
                "src/demosaic/spectral_ca.py",
                "src/demosaic/ca_optics.py",
                "scripts/spectral_interventions.py",
                "scripts/train_supported_ca.py",
            )
        },
    }
    save = out / "resume.pt"
    history = []
    counts = {}
    elapsed = 0.0
    start = 0
    if save.exists():
        state = torch.load(save, map_location="cuda", weights_only=True)
        assert state["config"] == config
        for name, v in named.items():
            v.data.copy_(state["raw"][name])
        ema = state["ema"]
        opt.load_state_dict(state["optimizer"])
        start, elapsed, counts, history = (
            state["step"],
            state["seconds"],
            state["counts"],
            state["history"],
        )
    tick = time.monotonic()
    last = None
    for i in range(start, args.steps):
        gen = torch.Generator(device="cuda").manual_seed(seed + i)
        rng = np.random.default_rng(seed + i)
        shard = spec["shards"][
            int(np.random.default_rng(seed + i // 32).integers(len(spec["shards"])))
        ]
        path = bank / shard["file"]
        if last != path:
            assert sha(path) == shard["sha256"]
            images = np.load(path, mmap_mode="r")
            last = path
        n = 8
        scene = (
            torch.from_numpy(np.array(images[rng.choice(len(images), n, replace=False)], copy=True))
            .cuda()
            .int()
        )
        domain = ("photo", "optical", "photo", "wire", "photo", "field", "optical", "photo")[i % 8]
        if args.joint:
            domain = (
                "photo",
                "field",
                "photo",
                "intervention",
                "photo",
                "optical",
                "photo",
                "wire",
                "photo",
                "intervention",
                "photo",
                "field",
            )[i % 12]
            model.measurements.support.learned.requires_grad_(domain == "intervention")
        shot, read = PROFILES[rng.integers(len(PROFILES))]
        field = None
        if domain == "intervention":
            shot, read = PROFILES[4 + i % 4]
            raw, c, wb, matrix, target, inside = intervention(
                scene[:2], 224, gen, (shot, read), independent_color=True
            )
            n = len(raw)
            sigma = None
        elif domain == "photo":
            raw, c, wb, matrix, target = natural_batch(scene, seed + i, (shot, read))
            sigma = None
        else:
            if domain == "wire":
                scene = occluding_wire_background(scene, gen)
            meta = {}
            inp, field, c, wb, _, _, target = observe(
                scene,
                gen,
                size=64,
                metadata=meta,
                noise_profile=(shot, read),
                target_sigma_subtract=0.45,
                target_headroom=True,
                complex_lens=domain in ("field", "wire"),
            )
            raw = pack(inp[:, None])
            matrix = meta["camera_inverse"].inverse()
            # Noise in optical estimates and missing metadata are both present at inference.
            sigma = (
                (meta["sensor_sigma"].square() - meta["target_sigma"].square()).clamp_min(0).sqrt()
            )
            if i % 5 == 0:
                sigma = None
            elif i % 3 == 0:
                sigma = sigma.mean(1, keepdim=True).expand(-1, 3) * rng.uniform(0.55, 1.1)
        model.set_noise(shot, read)
        model.optical_sigma = sigma
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(
                raw, raw.clamp_min(0) * shot + read, c, wb, matrix, lens_offsets=field
            )
        cut = (..., slice(10, -10), slice(10, -10))
        pred = prediction[cut]
        truth = target[cut]
        energy = (pred - truth).square().mean((1, 2, 3)) + 3e-9
        rendered = (render(pred, wb, matrix) - render(truth, wb, matrix)).square().mean(
            (1, 2, 3)
        ) + 1e-8
        hi = F.max_pool2d(target, 3, 1, 1)[cut]
        lo = -F.max_pool2d(-target, 3, 1, 1)[cut]
        excursion = (pred - hi).clamp_min(0) + (lo - pred).clamp_min(0)
        loss = (
            0.52 * energy.log().mean()
            + 0.48 * rendered.log().mean()
            + 0.10 * (excursion.square().mean((1, 2, 3)) / energy.detach()).mean()
        )
        if args.joint and domain == "photo":
            teacher.set_noise(shot, read)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                guide = teacher(raw, raw.clamp_min(0) * shot + read, c, wb, matrix)[cut].float()
            signal_error = (guide - truth).square().mean((1, 2, 3)).detach() + 2e-7
            loss = (
                loss
                + 0.28
                * ((pred - guide).square().mean((1, 2, 3)) / signal_error).clamp(max=12).mean()
            )
        if domain == "intervention":
            before, after = prediction.chunk(2)
            change = target.chunk(2)[1] - target.chunk(2)[0]
            residual = after - before - change
            high = residual - F.avg_pool2d(residual, 9, 1, 4, count_include_pad=False)
            mask = inside[cut]
            norm = (change[cut].square() * mask).sum((1, 2, 3)) / (
                3 * mask.sum((1, 2, 3)).clamp_min(1)
            ) + 1e-7
            error = (high[cut].square() * (1 + 12 * (1 - mask))).mean((1, 2, 3))
            loss = 0.12 * loss + 0.88 * (error / norm).mean()
        if domain not in ("photo", "intervention"):
            # The sharp target need not project to the same blur as the observation.
            # Use the censored detector likelihood only at genuinely clipped sites.
            projected = DetectorGrid(raw, c, field).project(prediction.float())
            sat = raw >= 0.995
            likelihood = censored_normal_loss(
                projected, raw, shot * projected.detach().clamp_min(0) + read + 2e-5
            )
            loss = loss + 0.003 * (likelihood * sat).sum() / sat.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(named.values(), 2)
        for opts, (_, rate) in zip(opt.param_groups, groups):
            opts["lr"] = rate * (0.09 + 0.91 * (1 + math.cos(math.pi * i / args.steps)) / 2)
        opt.step()
        with torch.no_grad():
            for k, v in named.items():
                ema[k].lerp_(v, max(0.006, 1 / (i + 1)))
        counts[domain] = counts.get(domain, 0) + n
        if (i + 1) % 100 == 0 or i + 1 == args.steps:
            assert torch.isfinite(loss)
            seconds = elapsed + time.monotonic() - tick
            history.append({"step": i + 1, "loss": loss.item(), "seconds": seconds})
            print(history[-1], flush=True)
            tmp = save.with_suffix(".partial")
            torch.save(
                {
                    "config": config,
                    "step": i + 1,
                    "seconds": seconds,
                    "counts": counts,
                    "history": history,
                    "raw": {k: v.detach() for k, v in named.items()},
                    "ema": ema,
                    "optimizer": opt.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, save)
    weights.update({k: v.cpu().contiguous() for k, v in ema.items()})
    final = out / (
        "spectral-ca-optical-joint.safetensors" if args.joint else "spectral-ca-optical.safetensors"
    )
    save_file(weights, final, metadata=md)
    (out / "training.json").write_text(
        json.dumps(
            {
                "config": config,
                "updates": args.steps,
                "examples": sum(counts.values()),
                "counts": counts,
                "seconds": history[-1]["seconds"],
                "history": history,
                "checkpoint_sha256": sha(final),
                "weights": "EMA",
                "parent": md["parent"],
                "parent_component_sha256": sha(parent),
                "direct_inverse_sha256": md["direct_inverse_sha256"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
