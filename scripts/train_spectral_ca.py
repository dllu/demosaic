"""Fit a calibrated Bayer measurement split and a pretrained restoration readout."""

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
from train_direct_ca import objective

from demosaic import ca_optics, spectral_ca
from demosaic.cfa import pack
from demosaic.release_models import MODES
from demosaic.spectral_ca import build_spectral

# Reuse a finite set of physical shot/read priors so the Quality trunk can cache
# its variance-stabilizer tables. None comes from a protected test exposure.
PROFILES = [
    (0.0, 0.0),
    (1.0e-5, 2.0e-9),
    (4.0e-5, 1.0e-8),
    (0.00016, 8.0e-8),
    (0.00045, 4.0e-7),
    (0.0011, 2.0e-6),
    (0.0018, 8.0e-6),
    (0.0035, 1.9e-5),
]


def textured_scenes(scene, generator, size):
    """Place curved and interrupted wires, isolated lines and flat controls over dark backgrounds."""
    b = len(scene)
    side = 2 * size + 44

    def draw(*shape):
        return torch.rand((b, *shape), device=scene.device, generator=generator)

    axis = (torch.arange(side, device=scene.device) - side / 2) / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    x, y = x[None, None], y[None, None]
    angle = draw(1, 1, 1) * torch.pi
    angle = torch.cat((angle, angle + 0.35 + 2.3 * draw(1, 1, 1)), 1)
    proj = (
        x * angle.cos() + y * angle.sin() + (0.00003 * draw(2, 1, 1) - 0.000015) * (x + y).square()
    )
    pitch = 4 + 20 * draw(2, 1, 1)
    dist = ((proj / pitch + draw(2, 1, 1) + 0.5) % 1 - 0.5) * pitch
    strand = torch.exp(-0.5 * (dist / (0.32 + 1.25 * draw(2, 1, 1))).square())
    # Independent material gaps and occluding rails teach termination as well as continuity.
    holes = ((x - side * 0.3 * (draw(2, 1, 1) - 0.5)) / (3 + 20 * draw(2, 1, 1))).square() + (
        (y - side * 0.3 * (draw(2, 1, 1) - 0.5)) / (4 + 24 * draw(2, 1, 1))
    ).square()
    strand *= ((holes - 1) * 14).sigmoid()
    strand *= draw(2, 1, 1) > 0.16
    wires = (strand * (0.06 + 0.7 * draw(2, 1, 1))).sum(1, keepdim=True)
    rgb = scene.permute(0, 3, 1, 2).float() / 65535
    rgb = torch.nn.functional.interpolate(rgb, (side, side), mode="bilinear", align_corners=False)
    level = 2 ** (-10 + 7 * draw(1, 1, 1))
    tint = 0.45 + 0.9 * draw(3, 1, 1)
    bg = level * tint * (0.75 + 0.18 * rgb + 0.002 * x * draw(1, 1, 1))
    rail = (
        (
            x * (angle[:, :1] + 0.6).cos()
            + y * (angle[:, :1] + 0.6).sin()
            - 18 * (draw(1, 1, 1) - 0.5)
        ).abs()
        < (0.8 + 3 * draw(1, 1, 1))
    ) & (draw(1, 1, 1) > 0.5)
    img = bg + level * wires * (0.35 + draw(3, 1, 1)) * (draw(1, 1, 1) > 0.16)
    img = torch.where(rail, bg * 0.55, img)
    return (img.clamp(0, 1) * 65535).round().permute(0, 2, 3, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    bank = json.loads((args.bank / "bank.json").read_text())
    if bank["photo_sources"] != 90778:
        raise ValueError("Expected the pinned full QI training split")
    recipe = {
        "seed": 381291,
        "bank_sha256": digest(args.bank / "bank.json"),
        "parent": MODES["quality"].sha256,
        "source_sha256": {
            Path(f).name: digest(f) for f in (__file__, spectral_ca.__file__, ca_optics.__file__)
        },
    }
    torch.manual_seed(recipe["seed"])
    torch.set_num_threads(3)
    model, _ = build_spectral(confirm=False)
    model.measurements.train()
    tail = model.backbone.pretrained_rgb.network.m_tail
    tail.requires_grad_(True)
    params = dict(model.measurements.named_parameters(prefix="measurements"))
    params["tail.weight"] = tail.weight
    ema = {k: v.detach().clone() for k, v in params.items()}
    groups = [
        {"params": list(model.measurements.optical.parameters()), "lr": 0.0005},
        {"params": [model.measurements.parameters_raw], "lr": 0.005},
        {"params": list(tail.parameters()), "lr": 0.000006},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.00001)
    state = out / "resume.pt"
    step = examples = done = 0
    elapsed = 0.0
    logs = []
    if state.exists():
        saved = torch.load(state, weights_only=True, map_location="cuda")
        if recipe != saved["recipe"]:
            raise ValueError("Training recipe changed")
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(saved["params"][k])
        ema = saved["ema"]
        opt.load_state_dict(saved["opt"])
        step, examples, done, elapsed, logs = [
            saved[k] for k in ("step", "examples", "done", "elapsed", "logs")
        ]
    start = time.monotonic()
    shards = bank["shards"]
    for j, idx in enumerate(np.random.default_rng(39182).permutation(len(shards))):
        if j < done:
            continue
        shard = args.bank / shards[idx]["file"]
        if digest(shard) != shards[idx]["sha256"]:
            raise ValueError("Canvas shard hash mismatch")
        canvas = torch.from_numpy(np.load(shard)).cuda().to(torch.int32)
        gen = torch.Generator(device="cuda").manual_seed(51381 + j)
        for subset in torch.randperm(len(canvas), generator=gen, device="cuda").split(16):
            inp = canvas[subset]
            noise = PROFILES[(step * 5 + step // 8) % len(PROFILES)]
            size = 64
            optically_ideal = step % 3 == 0
            if step % 8 == 5:
                # Add a large-context optical case as well as each photo in the bank.
                with torch.no_grad():
                    big = textured_scenes(inp[:4], gen, 192)
                batches = [
                    (big, 192, False, PROFILES[5 + (j % 3)]),
                    (inp, size, optically_ideal, noise),
                ]
            else:
                batches = [(inp, size, optically_ideal, noise)]
            for scene, n, ideal, coeff in batches:
                md = {}
                raw, field, colors, wb, _shot, _read, gt = ca_optics.observe(
                    scene,
                    gen,
                    n,
                    metadata=md,
                    noise_profile=coeff,
                    target_sigma_subtract=0.45,
                    ideal_lens=ideal,
                )
                model.set_noise(*coeff)
                packed = pack(raw[:, None])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(
                        packed,
                        packed.clamp_min(0) * coeff[0] + coeff[1],
                        colors,
                        wb,
                        md["camera_inverse"].inverse(),
                        lens_offsets=None if ideal else field,
                    )
                loss = objective(pred, gt, wb)
                if n > 64:
                    # Compare signed local Fourier coefficients to sharp, finite-pixel truth.
                    # Removing the mean prevents the exposure from dominating the wire loss.
                    g = gt[:, 1, 16:-16, 16:-16]
                    d = pred[:, 1, 16:-16, 16:-16] - g
                    win = torch.hann_window(d.shape[-1], device=d.device)
                    ft = torch.fft.rfft2(
                        (d - d.mean((-1, -2), keepdim=True)) * win * win[:, None], norm="ortho"
                    )
                    target = torch.fft.rfft2(
                        (g - g.mean((-1, -2), keepdim=True)) * win * win[:, None], norm="ortho"
                    )
                    scale = g.mean((-1, -2), keepdim=True) + 0.001
                    weight = (target.abs() / scale).clamp(max=3).detach()
                    loss = loss + 0.025 * (weight * ft.abs() / scale).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
                for group, lr in zip(opt.param_groups, (0.0005, 0.005, 0.000006)):
                    group["lr"] = lr * (0.12 + 0.88 * (1 + math.cos(math.pi * j / len(shards))) / 2)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(ema.values()), list(params.values()), max(0.008, 1 / (step + 1))
                    )
                step += 1
                examples += len(scene)
        if (j + 1) % 20 == 0 or j + 1 == len(shards):
            secs = elapsed + time.monotonic() - start
            logs.append(
                {
                    "shard": j + 1,
                    "step": step,
                    "examples": examples,
                    "seconds": secs,
                    "loss": loss.item(),
                }
            )
            if not math.isfinite(logs[-1]["loss"]):
                raise RuntimeError("Nonfinite training loss")
            torch.save(
                {
                    "recipe": recipe,
                    "params": {k: v.detach() for k, v in params.items()},
                    "ema": ema,
                    "opt": opt.state_dict(),
                    "step": step,
                    "examples": examples,
                    "done": j + 1,
                    "elapsed": secs,
                    "logs": logs,
                },
                out / "pending.pt",
            )
            os.replace(out / "pending.pt", state)
            print(logs[-1], flush=True)
    path = out / "spectral-ca-v1.safetensors"
    save_file(
        {k: v.cpu().contiguous() for k, v in ema.items()},
        path,
        metadata={"weights": "EMA", "step": str(step), "parent": recipe["parent"]},
    )
    receipt = {
        "experiment": "spectral-ca-v1",
        "parent": recipe["parent"],
        "checkpoint_sha256": digest(path),
        "weights": "EMA",
        "updates": step,
        "examples": examples,
        "training_seconds": elapsed + time.monotonic() - start,
        "recipe": recipe,
        "log": logs,
    }
    (out / "training.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
