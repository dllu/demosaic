"""Matched training-only extension with physical wire opacity and independent photographic backdrops."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from demosaic.ca_optics import optical_blur
from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.unified_gat import UnifiedGAT, signed_gat
from fixed_qualitative import sha
from train_unified_gat import objective, predict, teacher_batch
from unified_training_data import PhysicsBatches, PROFILES, spectral_error
from unified_training_optics import training_lens


def materials(
    scene,
    size,
    g,
    noise,
    *,
    natural_reflectance=False,
    return_expectation=False,
    return_layers=False,
    independent_occlusions=False,
):
    """Registered pairs with one finite wire family inserted before optics, CFA and noise."""
    n = len(scene)
    dev = scene.device

    def draw(*dims):
        return torch.rand((n, *dims), generator=g, device=dev)

    def pair(v):
        return torch.cat((v, v))

    phase = draw(1, 1) * (2 * torch.pi)
    y, x = torch.meshgrid(
        (torch.arange(2 * size, device=dev) + 0.5) / 2 - size / 2,
        (torch.arange(2 * size, device=dev) + 0.5) / 2 - size / 2,
        indexing="ij",
    )

    def opacity(angle):
        pitch = 4.5 + 15 * draw(1, 1)
        pos = (
            x * angle.cos() + y * angle.sin() + 0.00020 * (draw(1, 1) - 0.5) * x * y
        ) / pitch + draw(1, 1)
        distance = (pos - pos.round()) * pitch
        return (-0.5 * (distance / (0.32 + 0.95 * draw(1, 1))).square()).exp()

    o1 = opacity(phase)[:, None]
    o2 = opacity(phase + 0.6 + 1.9 * draw(1, 1))[:, None]
    # A weak foreground mesh can share the field of view with much brighter structures.
    angle = torch.pi * draw(1, 1)
    v = x * angle.cos() + y * angle.sin()
    bound = size * (0.13 + 0.22 * draw(1, 1)) + 0.05 * size * (y / 45 + phase).sin()
    sign = torch.where(draw(1, 1) < 0.5, -1, 1)
    window = (sign * v < bound)[:, None]
    img = F.interpolate(
        scene.permute(0, 3, 1, 2).float() / 65535,
        (2 * size, 2 * size),
        mode="bilinear",
        align_corners=False,
    )
    wb = 2 ** (-0.5 + 2.3 * draw(3))
    wb[:, 1] = 1
    inv = draw(3, 3) * 0.22
    inv = inv + torch.diag_embed(1 - inv.sum(2))
    photo = (inv @ img.flatten(2)).reshape_as(img) / wb[:, :, None, None]
    level = 2 ** (-10.5 + 7.5 * draw(1, 1, 1))
    tint = (0.32 + 1.2 * draw(3, 1, 1)) / wb[:, :, None, None]
    under = (
        (0.72 + (photo / (0.1 + photo.mean((-2, -1), keepdim=True))) * (0.15 + 0.7 * draw(1, 1, 1)))
        * level
        * tint
    )
    base = torch.where(
        window | (draw(1, 1, 1) < 0.35), under, photo * 2 ** (-2 + 4 * draw(1, 1, 1))
    )
    wire = level * tint * 2 ** (-1.7 + 3.4 * draw(3, 1, 1))
    if natural_reflectance:
        # Metals and painted wires often change all three channels together.
        # Other pairs sample the scene's own foreground/background chromaticities.
        neutral = 2 ** (-1.6 + 3.2 * draw(1, 1, 1) + 0.18 * (draw(3, 1, 1) - 0.5))
        measured_color = photo[..., size // 2 : size, size // 2 : size].mean((-2, -1), keepdim=True)
        measured_color = measured_color / measured_color.mean(1, keepdim=True).clamp_min(0.01)
        style = draw(1, 1, 1)
        wire = torch.where(
            style < 0.68,
            level * tint * neutral,
            torch.where(style < 0.91, level * neutral * measured_color, wire),
        )
    # Both families reflect the same foreground radiance. At intersections opacity saturates.
    alpha = 0.18 + 0.82 * draw(1, 1, 1)
    common = o2 * alpha * (draw(1, 1, 1) > 0.30)
    changed = o1 * alpha * (draw(1, 1, 1) > 0.12)
    if natural_reflectance:
        present = draw(1, 1, 1) >= 0.14
        common, changed = common * present, changed * present
    if return_layers:
        if independent_occlusions:

            def visibility():
                tilt = torch.pi * draw(1, 1)
                edge = x * tilt.cos() + y * tilt.sin()
                edge += 0.09 * size * (y / (0.13 * size) + 6 * draw(1, 1)).sin()
                distance = edge + size * (draw(1, 1) - 0.5)
                own = (0.5 + distance / (0.25 + 2 * draw(1, 1))).clamp(0, 1)[:, None]
                kind = draw(1, 1, 1)
                return torch.where(kind < 0.3, 1, torch.where(kind < 0.55, window, own))

            return (
                base,
                wire,
                common * visibility(),
                changed * visibility(),
                wb,
                inv,
                common,
                changed,
            )
        return base, wire, common * window, changed * window, wb, inv
    common, changed = common * window, changed * window
    before = torch.lerp(base, wire, common)
    after = torch.lerp(before, wire, changed)
    fine = torch.cat((before, after))
    gt = F.avg_pool2d(fine, 2)
    warp, prior, avail, truth = training_lens(n, size, g, device=dev, pairs=True, return_truth=True)
    sigma = pair((0.16 + 1.5 * draw(1)) * (0.82 + 0.36 * draw(3)))
    filtered = F.avg_pool2d(warp(optical_blur(fine, sigma)), 2)
    colors = pair(
        torch.stack([color_indices(p, device=dev) for p in PATTERNS])[
            torch.randint(4, (n,), generator=g, device=dev)
        ]
    )
    low, high = mosaic(filtered, colors).chunk(2)
    shot, read = noise
    common_signal = torch.minimum(low, high).clamp_min(0)
    shared = (
        torch.poisson(common_signal / shot, generator=g) * shot
        + torch.randn(low.shape, device=dev, generator=g) * read**0.5
    )
    raw = torch.cat(
        [
            shared + torch.poisson((v - common_signal).clamp_min(0) / shot, generator=g) * shot
            for v in (low, high)
        ]
    ).clamp(-0.03, 1)
    raw = (raw * 65535).round() / 65535
    return dict(
        sensor_frame=warp.sensor_frame,
        **({"detector_mean": torch.cat((low, high)).clamp_min(0)} if return_expectation else {}),
        raw=raw,
        colors=colors,
        wb=pair(wb),
        matrix=pair(inv.inverse()),
        target=gt,
        mask=None,
        shot=raw.new_full((2 * n,), shot),
        read=raw.new_full((2 * n,), read),
        truth_field=truth,
        field=prior,
        available=avail,
        sigma=sigma,
        blur_prior=torch.where(pair(draw(1)) < 0.55, sigma * pair(0.8 + 0.4 * draw(1)), -1),
        domain="intervention",
        support=F.avg_pool2d(window.float(), 2),
    )


def response_loss(z, b):
    """Score the phase and amplitude on local patches of the changed surface and matched blanks."""
    gt = signed_gat(b["target"], b["shot"], b["read"])
    dif = lambda v: v.chunk(2)[1] - v.chunk(2)[0]
    err, truth = dif(z), dif(gt)
    # Each subwindow has its own energy normalization so bright neighboring material
    # cannot dominate the weak lines. A sensor-derived floor bounds the cost of nulls.
    k = 72

    def patches(v):
        p = v[..., 8:-8, 8:-8].unfold(2, k, k // 2).unfold(3, k, k // 2)
        return p.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, k, k)

    pred, target = patches(err), patches(truth)
    norm = target.square().mean((-2, -1), keepdim=True).sqrt() + 0.0018
    local = ((pred - target) / norm).square().mean((-2, -1))
    return torch.log1p(local).mean() + 2 * spectral_error(pred, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("state", type=Path)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=6)
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    teachers = Path(".cache/unified-physics-v2/teachers")
    idx = json.loads((teachers / "index.json").read_text())
    pool = PhysicsBatches(
        [Path(".cache/ca-direct-v1/bank0"), Path(".cache/unified-gat-v1/bank2")],
        Path(".cache/unified-gat-v1/pairs"),
    )
    torch.manual_seed(282914)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    initial = torch.load(a.state, map_location="cpu", weights_only=True, mmap=True)
    model = UnifiedGAT().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(initial["raw"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.load_state_dict(initial["ema"])
    aux = (
        list(model.lens.parameters())
        + list(model.condition.parameters())
        + list(model.backbone.m_tail.parameters())
    )
    ids = {id(p) for p in aux}
    opt = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if id(p) not in ids]}, {"params": aux}],
        fused=True,
    )
    opt.load_state_dict(initial["optimizer"])
    start = initial["step"]
    assert start == 4000
    parent = sha(a.state)
    del initial
    counts = {}
    elapsed = 0.0
    offset = 0
    if (out / "resume.pt").exists():
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        assert state["parent"] == parent and state["budget"] == a.steps
        model.load_state_dict(state["raw"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        offset, elapsed, counts = state["updates"], state["seconds"], state["counts"]
        del state
    tick = time.monotonic()
    for i in range(offset, a.steps):
        seed = 382019 + i
        rng = np.random.default_rng(seed)
        g = torch.Generator(device="cuda").manual_seed(seed)
        if i % 4 in (0, 2):
            n = max(1, a.batch // 2)
            scene = pool.sources.batch(start + i, n, rng)
            b = materials(
                scene, int(rng.choice([160, 192, 224])), g, PROFILES[int(rng.integers(3, 8))]
            )
            label = "physical intervention"
        elif i % 8 == 1:
            b = teacher_batch(teachers, idx["files"][int(rng.integers(len(idx["files"])))])
            label = "distillation/" + b["domain"]
        else:
            material = ["native", "flat", "optical", "paired", "field", "native", "flat", "native"][
                (i // 2) % 8
            ]
            b = pool.batch(start + i, a.batch, seed=seed, material=material)
            label = material
        z, est = predict(model, b)
        loss = objective(z, est, b, i, a.steps)
        if label == "physical intervention":
            loss = loss + 2.5 * response_loss(z, b)
        f = 0.40 + 0.60 * (1 + np.cos(np.pi * i / a.steps)) / 2
        opt.param_groups[0]["lr"] = 3e-5 * f
        opt.param_groups[1]["lr"] = 1.6e-4 * f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), [p.detach() for p in model.parameters()], 0.006
            )
        counts[label] = counts.get(label, 0) + len(z)
        step = i + 1
        if step % 100 == 0:
            print(step, label, float(loss.detach()), round(time.monotonic() - tick, 1), flush=True)
        if step % 500 == 0 or step == a.steps:
            seconds = elapsed + time.monotonic() - tick
            record = dict(
                parent=parent,
                budget=a.steps,
                updates=step,
                seconds=seconds,
                counts=counts,
                examples=sum(counts.values()),
            )
            torch.save(
                dict(
                    **record,
                    raw=model.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=opt.state_dict(),
                ),
                out / "resume.tmp",
            )
            os.replace(out / "resume.tmp", out / "resume.pt")
            if step in (500, 1000, 2000, a.steps):
                path = out / f"ema-{step:06}.safetensors"
                save_file(
                    {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
                    path,
                    metadata=dict(
                        architecture="UnifiedPhysicsGAT",
                        coordinates="noise-scaled",
                        weights="EMA",
                        step=str(start + step),
                        donor=idx["quality_sha256"],
                    ),
                )
            if step == a.steps:
                (out / "training.json").write_text(
                    json.dumps(
                        {
                            **record,
                            "checkpoint_sha256": sha(path),
                            "trainer_sha256": sha(Path(__file__)),
                            "teacher_index": sha(teachers / "index.json"),
                            "start_step": start,
                        },
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
