"""Fit local texture support and the joint Bayer readout on independent training observations."""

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
from train_spectral_ca import PROFILES

from demosaic.ca_optics import observe
from demosaic.cfa import PATTERNS, color_indices, mosaic, pack, unpack
from demosaic.color import render
from demosaic.data import camera_pair
from demosaic.paired_training import PairedDataset
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral
from demosaic.spectral_support import LocalSpectralSupport, SensorReadout, SpatialSpectralSupport


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wire_batch(seed, count, size, background=None, *, lens=None, metadata=None):
    """Random finite wires, apertures, occluders and blank fields at 2× sensor resolution."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def draw(*dims):
        return torch.rand(count, *dims, device="cuda", generator=g)

    a = (torch.arange(2 * size, device="cuda") + 0.5) / 2 - size / 2
    y, x = torch.meshgrid(a, a, indexing="ij")
    theta = draw(1, 1) * torch.pi
    u = x * theta.cos() + y * theta.sin()
    v = -x * theta.sin() + y * theta.cos()
    shifted = u - size * (draw(1, 1) - 0.5) * 0.5
    kind = (draw(1, 1) * 6).long()
    inside = torch.where(
        kind == 0,
        shifted < 0,
        torch.where(
            kind == 1,
            torch.maximum(
                (shifted / (size * (0.04 + 0.20 * draw(1, 1)))).abs(),
                (v / (size * (0.05 + 0.23 * draw(1, 1)))).abs(),
            )
            > 1,
            torch.where(kind == 2, shifted.abs() > size * (0.025 + 0.10 * draw(1, 1)), kind != 3),
        ),
    )
    curve = 0.00018 * (draw(1, 1) - 0.5) * x * y
    level = 2 ** (-10 + 5 * draw(1, 1))
    pattern = 0
    for angle in [theta + draw(1, 1) * 1.3, theta + 1.1 + draw(1, 1) * 1.6]:
        pitch = 5 + 11 * draw(1, 1)
        phase = (x * angle.cos() + y * angle.sin() + curve) / pitch + draw(1, 1)
        dist = (phase - phase.round()) * pitch
        ridge = torch.exp(-0.5 * (dist / (0.45 + draw(1, 1))) ** 2) - 0.16
        wave = torch.where(draw(1, 1) > 0.45, ridge, (2 * torch.pi * phase).cos() * 0.55)
        pattern = pattern + (0.10 + 0.8 * draw(1, 1)) * wave
    base = level * (1 + x * (draw(1, 1) - 0.5) / size * 0.5 + y * (draw(1, 1) - 0.5) / size * 0.5)
    edge = (shifted > 0) * level * (draw(1, 1) - 0.4) * (draw(1, 1) > 0.65)
    z = base + edge + level * pattern * inside
    tint = 0.45 + 1.15 * draw(3, 1, 1)
    fine = (z[:, None] * tint).clamp_min(0)
    if background is not None:
        # Weak structures in the training photos may be visible almost entirely
        # in one color. Simulate colored wires independently of the underlay.
        modulation = level[:, None] * pattern[:, None] * inside[:, None]
        wire_tint = tint * (0.40 + 1.25 * draw(3, 1, 1))
        fine = fine + modulation * (wire_tint - tint)
        photo = F.interpolate(
            background.permute(0, 3, 1, 2).float() / 65535,
            size=fine.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        photo = photo / (0.03 + photo.mean((-2, -1), keepdim=True))
        fine = (fine + level[:, None] * (0.12 + 0.7 * draw(1, 1, 1)) * photo).clamp_min(0)
    gt = F.avg_pool2d(fine, 2)
    sigma = 0.38 + 1.0 * draw(1, 1)
    axis = torch.arange(-8, 9, device="cuda").view(1, 1, -1)
    kernel = (-0.5 * (axis / (2 * sigma)) ** 2).softmax(-1).repeat_interleave(3, 0)
    value = fine.reshape(1, count * 3, 2 * size, 2 * size)
    value = F.conv2d(
        F.pad(value, (8, 8, 0, 0), mode="replicate"), kernel[:, None], groups=count * 3
    )
    value = F.conv2d(
        F.pad(value, (0, 0, 8, 8), mode="replicate"), kernel.unsqueeze(-1), groups=count * 3
    )
    if metadata is not None:
        metadata["sigma"] = sigma.reshape(count, 1).expand(count, 3)
    light = value.reshape_as(fine)
    clean = F.avg_pool2d(light if lens is None else lens(light), 2)
    colors = torch.stack([color_indices(z, device="cuda") for z in PATTERNS])[
        torch.randint(4, (count,), device="cuda", generator=g)
    ]
    shot, read = PROFILES[4 + seed % 4]
    sites = mosaic(clean, colors)
    raw = torch.poisson(sites.clamp_min(0) / shot, generator=g) * shot + torch.randn(
        sites.shape, device="cuda", generator=g
    ) * math.sqrt(read)
    wb = raw.new_tensor([1.55, 1, 1.8]).expand(count, -1)
    matrix = torch.eye(3, device="cuda")[None].expand(count, -1, -1)
    return raw, colors, wb, matrix, gt, shot, read, F.avg_pool2d(inside[:, None].float(), 4)


def natural_batch(scene, seed, noise):
    rng = np.random.default_rng(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = len(scene)
    size = 96
    y, x = rng.integers(0, scene.shape[1] - size + 1, 2)
    rgb = scene[:, y : y + size, x : x + size].permute(0, 3, 1, 2).float() / 65535
    rgb = rgb.rot90(seed % 4, (-2, -1))
    inv = torch.rand(n, 3, 3, device="cuda", generator=g) * 0.14
    inv = inv + torch.diag_embed(1 - inv.sum(2))
    w = torch.rand(n, 3, device="cuda", generator=g) * 1.7 + 1.05
    w[:, 1] = 1
    exposure = 2 ** (torch.rand(n, 1, 1, 1, device="cuda", generator=g) * 5.5 - 3)
    clean, gt = camera_pair(rgb * exposure, inv, w, reconstruct_highlights=True)
    colors = torch.stack([color_indices(p, device="cuda") for p in PATTERNS])[
        torch.randint(4, (n,), device="cuda", generator=g)
    ]
    shot, read = noise
    sites = mosaic(clean, colors).clamp_min(0)
    noisy = (
        torch.poisson(sites / shot, generator=g) * shot
        + torch.randn(sites.shape, device="cuda", generator=g) * math.sqrt(read)
        if shot
        else sites
    )
    raw = (noisy.clamp(-0.025, 1) * 65535).round() / 65535
    return raw, colors, w, inv.inverse(), gt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--support-steps", type=int, default=480)
    p.add_argument("--bank", type=Path, default=Path(".cache/ca-direct-v1/bank1"))
    p.add_argument(
        "--pairs",
        type=Path,
        default=Path(
            ".cache/current-quality-20261023-v1/paired-reference-outliers-v1/work/cleaned-train32-v1/manifest.json"
        ),
    )
    p.add_argument(
        "--spatial",
        action="store_true",
        help="Train multiscale spatial support and a symmetric residual readout.",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    seed = 739037 if args.spatial else 933819
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    parent = (
        Path("src/demosaic/weights/spectral-ca-supported.safetensors")
        if args.spatial
        else checkpoint_path("spectral-ca")
    )
    model, _ = build_spectral(parent)
    quality, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    model.backbone.load_state_dict(quality.state_dict())
    model.requires_grad_(False)
    support = model.measurements.support = (
        SpatialSpectralSupport() if args.spatial else LocalSpectralSupport()
    ).cuda()
    model.measurements.finite_aperture = args.spatial
    model.paired_views = args.spatial
    model.measurements.condition_optics = True
    if model.sensor_readout is None:
        model.sensor_readout = SensorReadout().cuda()
    readout = model.sensor_readout.requires_grad_(True)
    index = json.loads((args.bank / "bank.json").read_text())
    cfg = {
        "parent_component_sha256": sha(parent),
        "parent": MODES["quality"].sha256,
        "seed": seed,
        "spatial": args.spatial,
        "steps": args.steps,
        "support_steps": args.support_steps,
        "bank_sha256": sha(args.bank / "bank.json"),
        "pairs_sha256": sha(args.pairs),
        "sources": {
            str(f): sha(f)
            for f in [
                Path(__file__),
                Path("src/demosaic/spectral_support.py"),
                Path("src/demosaic/spectral_ca.py"),
                Path("src/demosaic/ca_optics.py"),
            ]
        },
    }
    # Keep the general decoder anchored at the trained Quality solution. The
    # physical optical inverse and a single sensor-conditioned readout see every domain.
    parameters = {
        **dict(support.named_parameters(prefix="measurements.support")),
        **dict(readout.named_parameters(prefix="sensor_readout")),
    }
    optimizer = torch.optim.AdamW(
        [
            {"params": support.parameters(), "lr": 0.0012},
            {"params": readout.parameters(), "lr": 0.00048},
        ],
        weight_decay=1e-5,
    )
    ema = {k: v.detach().clone() for k, v in parameters.items()}
    step = 0
    elapsed = 0
    counts = {}
    history = []
    resume = args.out / "resume.pt"
    if resume.is_file():
        state = torch.load(resume, weights_only=True, map_location="cuda")
        assert state["config"] == cfg
        for k, v in parameters.items():
            v.data.copy_(state["weights"][k])
        optimizer.load_state_dict(state["optimizer"])
        ema = state["ema"]
        step = state["step"]
        elapsed = state["seconds"]
        counts = state["counts"]
        history = state["history"]
    dataset = PairedDataset(args.pairs, patch_size=128, seed=137635)
    paired = {}
    for j in range(1536):
        b = dataset[j]
        paired.setdefault((float(b["shot"]), float(b["read"])), []).append(b)
    pool = list(paired.items())
    cache = {}
    tick = time.monotonic()
    print("prepared", len(pool), "paired noise groups", flush=True)

    def bank_batch(i, rng, n):
        # Lock each short block to one shard. Samples and crop positions vary on every update.
        j = int(np.random.default_rng(seed + i // 12).integers(len(index["shards"])))
        shard = index["shards"][j]
        path = args.bank / shard["file"]
        if path not in cache:
            assert sha(path) == shard["sha256"]
            cache.clear()
            cache[path] = np.load(path, mmap_mode="r")
        a = cache[path]
        return (
            torch.from_numpy(np.array(a[rng.choice(len(a), n, replace=False)], copy=True))
            .cuda()
            .int()
        )

    def checkpoint(i):
        secs = elapsed + time.monotonic() - tick
        state = {
            "config": cfg,
            "step": i,
            "seconds": secs,
            "optimizer": optimizer.state_dict(),
            "ema": ema,
            "weights": {k: v.detach() for k, v in parameters.items()},
            "counts": counts,
            "history": history,
        }
        pending = resume.with_suffix(".tmp")
        torch.save(state, pending)
        os.replace(pending, resume)
        return secs

    domains = (
        "native",
        "paired",
        "optical",
        "native",
        "paired",
        "wire",
        "native",
        "optical",
        "paired",
        "native",
        "paired",
        "native",
    )
    if args.spatial:
        domains = ("native", "optical", "paired", "optical", "wire", "native", "paired", "optical")
    for i in range(step, args.steps):
        rng = np.random.default_rng(seed + i)
        noise = PROFILES[int(rng.integers(len(PROFILES)))]
        domain = (
            "support"
            if i < args.support_steps
            else domains[(i - args.support_steps) % len(domains)]
        )
        mask = None
        maps = None
        if domain in ("wire", "support"):
            x, c, wb, mat, target, shot, read, present = wire_batch(
                seed + i,
                5,
                256 if i % 4 else 384,
                background=bank_batch(i, rng, 5) if args.spatial else None,
            )
            if domain == "support":
                # The candidate green-derived template is independent of red/blue photon noise.
                # Capture only the local classifier's result for exact synthetic support supervision.
                gates = []
                hook = support.register_forward_hook(
                    lambda module, inputs, result, history=gates: history.append(result)
                )
                model.measurements.separate(
                    x,
                    c,
                    x.new_tensor(shot).reshape(1, 1, 1, 1),
                    x.new_tensor(read).reshape(1, 1, 1, 1),
                )
                hook.remove()
                gate = gates[0][:, :, 6:-6, 6:-6]
                label = present[:, :, 6:-6, 6:-6]
                if args.spatial:
                    # Balance interiors and exteriors by area, and emphasize the
                    # locations where extrapolation can invent a missing crossing.
                    nearby = F.avg_pool2d(label, 17, 1, 8, count_include_pad=False)
                    weight = 1 + 5 * (label - nearby).abs()
                    positive = (label * weight).sum().clamp_min(1)
                    negative = ((1 - label) * weight).sum().clamp_min(1)
                    probability = gate.clamp(1e-6, 1 - 1e-6)
                    loss = -(
                        0.58 * (label * weight * probability.log()).sum() / positive
                        + 0.42 * ((1 - label) * weight * (-probability).log1p()).sum() / negative
                    )
                else:
                    loss = F.binary_cross_entropy(
                        gate.clamp(1e-6, 1 - 1e-6), label, weight=1 + 1.5 * (1 - label)
                    )
        elif domain == "paired":
            (shot, read), examples = pool[int(rng.integers(len(pool)))]
            indices = rng.choice(len(examples), 6)
            batch = {k: torch.stack([examples[j][k] for j in indices]).cuda() for k in examples[0]}
            x, c, wb, mat, target, mask = [
                batch[k]
                for k in ("packed", "colors", "wb", "matrix", "sensor_reference", "sensor_mask")
            ]
        else:
            scene = bank_batch(i, rng, 10)
            shot, read = noise
            if domain == "native":
                x, c, wb, mat, target = natural_batch(scene, seed + i, noise)
            else:
                meta = {}
                raw, maps, c, wb, _, _, target = observe(
                    scene,
                    torch.Generator(device="cuda").manual_seed(seed + i),
                    64,
                    metadata=meta,
                    noise_profile=noise,
                    target_sigma_subtract=0.45,
                    target_headroom=True,
                    exposure_stops=(-3, 2),
                )
                x = pack(raw[:, None])
                mat = meta["camera_inverse"].inverse()
        if domain != "support":
            model.set_noise(shot, read)
            v = x.clamp_min(0) * shot + read
            # Gradients through the large frozen trunk are only useful when updating support.
            # Once its supervised fit is complete, freeze it for natural-domain calibration.
            if i == args.support_steps or (i == step and i >= args.support_steps):
                support.requires_grad_(False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, v, c, wb, mat, lens_offsets=maps)
            cut = (..., slice(12, -12), slice(12, -12))
            diff = pred[cut] - target[cut]
            if mask is not None:
                m = mask[cut]
                loss = (
                    (((diff.square() * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp_min(1)) + 2e-10)
                    .log()
                    .mean()
                )
            else:
                display = (render(pred, wb, mat) - render(target, wb, mat))[cut]
                physical = (
                    torch.where(target[cut] > 1, (pred[cut] - 1).clamp_max(0), diff)
                    if domain == "optical"
                    else diff
                )
                loss = (
                    0.78 * (display.square().mean((1, 2, 3)) + 1e-8).log().mean()
                    + 0.22 * (physical.square().mean((1, 2, 3)) + 2e-10).log().mean()
                )
            if args.spatial and domain == "optical":
                # The target is the unblurred finite sensor aperture. Govern the
                # PSF inverse with measured gradients and not with an ideal step.
                scale = 0.008 + target[cut].mean((1, 2, 3), keepdim=True).clamp_min(0)
                gradient_error = (
                    sum(
                        ((diff.diff(dim=k) / scale).square().mean((1, 2, 3)) + 1e-5).log().mean()
                        for k in (-2, -1)
                    )
                    * 0.5
                )
                loss = loss + 0.25 * gradient_error
            if domain == "native" and not args.spatial:
                # The extra symmetry view is a training teacher only. At deployment there is one pass.
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    quality.set_noise(shot, read)
                    mirror = quality(
                        pack(unpack(x).transpose(-1, -2).contiguous()),
                        pack(unpack(v).transpose(-1, -2).contiguous()),
                        c[:, [0, 2, 1, 3]],
                        wb,
                        mat,
                    ).transpose(-1, -2)
                e = (render(pred, wb, mat) - render(mirror, wb, mat))[cut]
                loss = loss + 0.10 * (e.square().mean((1, 2, 3)) + 1e-6).log().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 3)
        optimizer.param_groups[1]["lr"] = 0.00048 * (
            0.15
            + 0.85
            * (
                1
                + math.cos(
                    math.pi * max(0, i - args.support_steps) / (args.steps - args.support_steps)
                )
            )
            * 0.5
        )
        optimizer.step()
        counts[domain] = counts.get(domain, 0) + len(x)
        with torch.no_grad():
            for k, v in parameters.items():
                age = i + 1 if k.startswith("measurements.") else max(1, i + 1 - args.support_steps)
                ema[k].lerp_(v, max(0.012, 1 / age))
        if (i + 1) % 120 == 0 or i + 1 == args.steps:
            history.append(
                {
                    "step": i + 1,
                    "domain": domain,
                    "loss": float(loss.detach()),
                    "seconds": elapsed + time.monotonic() - tick,
                }
            )
            checkpoint(i + 1)
            print(history[-1], flush=True)
        if i + 1 == args.support_steps:
            with torch.no_grad():
                for k, v in parameters.items():
                    if k.startswith("measurements."):
                        v.copy_(ema[k])
    from safetensors.torch import load_file

    data = load_file(parent)
    for k, v in model.backbone.pretrained_rgb.network.m_up1.state_dict().items():
        if k.startswith(("3.", "4.")):
            data["decoder." + k] = v.cpu().contiguous()
    data["tail.weight"] = (
        model.backbone.pretrained_rgb.network.m_tail.weight.detach().cpu().contiguous()
    )
    data.update({k: v.cpu().contiguous() for k, v in ema.items()})
    name = "context" if args.spatial else "supported"
    out = args.out / f"spectral-ca-{name}.safetensors"
    # The new classifier has different channel counts and no inherited parameters.
    data = {k: v for k, v in data.items() if not k.startswith("measurements.support.") or k in ema}
    save_file(
        data,
        out,
        metadata={
            "weights": "EMA",
            "step": str(args.steps),
            "parent": MODES["quality"].sha256,
            "support_model": "spatial-v3" if args.spatial else "local-v2",
            "backbone_views": "2" if args.spatial else "1",
            "color_estimator": "measured",
        },
    )
    cfg.update(
        experiment="spectral-ca-context-v3" if args.spatial else "spectral-ca-supported-v2",
        weights="EMA",
        updates=args.steps,
        examples=sum(counts.values()),
        domain_examples=counts,
        training_seconds=checkpoint(args.steps),
        checkpoint_sha256=sha(out),
        history=history,
    )
    (args.out / "training.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
