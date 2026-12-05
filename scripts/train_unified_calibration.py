"""Continue the integrated model with sensor-scale calibration and finite-material supervision."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from demosaic.unified_gat import UnifiedGAT, signed_gat
from fixed_qualitative import sha
from train_unified_gat import objective, predict, teacher_batch
from train_unified_materials import materials, response_loss
from unified_training_data import PhysicsBatches, PROFILES


@torch.no_grad()
def tie_phase_dc(model):
    """Fold identical flat-field responses for the four subpixel phases into the existing kernels."""
    w = model.condition.weight.reshape(64, 4, 27, 3, 3)
    dc = w.mean((-1, -2), keepdim=True)
    w.sub_(dc - dc.mean(1, keepdim=True))


def lens_loss(model, b, g):
    """Keep physical estimates stable across enclosing sensor regions and prior dropout."""
    raw = b["raw"]
    n, _, h, w = raw.shape
    coords = b["truth_field"]
    z = signed_gat(raw, b["shot"], b["read"])
    # Extend the training exposure beyond its central scored region. The phase planes
    # stay on their own lattices and the central calibration truth is unchanged.
    # This loss acts only on the input lens encoder. Restoration sees the original exposure.
    extent = int(torch.randint(4, 10, (1,), generator=g, device=raw.device)) * 16

    def context(t, p):
        def mirrored(length):
            a = torch.arange(-p, length + p, device=t.device).remainder(2 * length)
            return torch.minimum(a, 2 * length - 1 - a)

        return t.index_select(-1, mirrored(t.shape[-1])).index_select(-2, mirrored(t.shape[-2]))

    shot, read = [b[k][:, None, None, None] for k in ("shot", "read")]
    c = read + 0.375 * shot.square()
    noise = torch.where(shot > 0, ((shot + c).sqrt() + c.sqrt()) / 2, read.sqrt())
    available = (torch.rand(n, 1, 1, 1, generator=g, device=raw.device) > 0.55).float() * b[
        "available"
    ]
    conditioning = context(b["field"] * available, extent * 2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        field, blur = model.lens(context(z, extent), b["colors"], conditioning, available, noise)
    cut = (..., slice(2 * extent, 2 * extent + h * 2), slice(2 * extent, 2 * extent + w * 2))
    return F.smooth_l1_loss(field[cut], coords, beta=0.2) + F.smooth_l1_loss(
        blur[cut], b["sigma"][:, :, None, None].expand(n, 3, h * 2, w * 2), beta=0.10
    )


def defective_sites(b, g, paired):
    """Add sparse hot and dead detector sites before packing enters the restoration."""
    raw = b["raw"]
    n = len(raw) // 2 if paired else len(raw)
    x = raw[:n]
    rand = lambda shape: torch.rand(shape, device=x.device, generator=g)
    p = 10 ** (-4.7 + 2.2 * rand((n, 1, 1, 1)))
    bad = rand(x.shape) < p
    level = 2 ** (-5 + 5.3 * rand(x.shape))
    hot = rand(x.shape) < 0.65
    if paired:
        bad, level, hot = (torch.cat((t, t)) for t in (bad, level, hot))
    # Detector faults and optics are independent. Avoid using a fault as a censored photon.
    b["raw"] = torch.where(bad, torch.where(hot, (raw + level).clamp(max=0.9999), raw * 0.04), raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("parent_state", type=Path)
    p.add_argument("parent_ema", type=Path)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--banks", type=Path, nargs="+", required=True)
    p.add_argument("--native-bank", type=Path)
    p.add_argument(
        "--long-context", action="store_true", help="Distill fresh larger sensor fields online"
    )
    p.add_argument(
        "--measured-geometry",
        action="store_true",
        help="Train with differential Bayer registration and paired optical acquisitions",
    )
    p.add_argument("--benchmark-steps", type=int, default=0)
    p.add_argument(
        "--repeat-supervision",
        action="store_true",
        help="Separate coherent detail from independent sensor noise",
    )
    p.add_argument("--until", type=int, help="Stop after saving this optimizer step for a handoff")
    a = p.parse_args()
    if a.measured_geometry and not a.long_context:
        p.error("--measured-geometry requires --long-context")
    if a.repeat_supervision and (not a.measured_geometry or a.batch % 4):
        p.error("--repeat-supervision requires --measured-geometry and a batch divisible by four")
    if a.until is not None and not (1 <= a.until <= a.steps):
        p.error("--until must be within the scheduled training budget")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    teachers = Path(".cache/unified-physics-v2/teachers")
    index = json.loads((teachers / "index.json").read_text())
    parent = sha(a.parent_ema)
    state_hash = sha(a.parent_state)
    torch.set_num_threads(2)
    torch.manual_seed(901725)
    torch.set_float32_matmul_precision("high")
    pool = PhysicsBatches(a.banks, Path(".cache/unified-gat-v1/pairs"), a.compact, a.native_bank)
    model = (
        UnifiedGAT(measured_flow=a.measured_geometry).cuda().to(memory_format=torch.channels_last)
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    special = (
        list(model.lens.parameters())
        + list(model.condition.parameters())
        + list(model.backbone.m_tail.parameters())
    )
    ids = {id(p) for p in special}
    opt = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if id(p) not in ids]}, {"params": special}],
        fused=True,
    )
    resume = out / "resume.pt"
    st = torch.load(
        resume if resume.exists() else a.parent_state,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(st["raw"])
    ema.load_state_dict(st["ema"])
    opt.load_state_dict(st["optimizer"])
    start, elapsed, counts = 0, 0.0, {}
    if resume.exists():
        assert (
            st["parent"] == parent
            and st["budget"] == a.steps
            and st["trainer"] == sha(Path(__file__))
        )
        start, elapsed, counts = st["updates"], st["seconds"], st["counts"]
    del st
    tie_phase_dc(model)
    tie_phase_dc(ema)
    if a.long_context:
        from unified_wide_training import draw_wide, load_teachers, opponent_loss, teach

        mentors = load_teachers()
    if a.measured_geometry:
        from fit_unified_lens import pair_loss
        from unified_wide_training import teacher_residual_loss
    if a.repeat_supervision:
        from unified_repeat_training import draw_repeats, repeat_loss
    tick = time.monotonic()
    for i in range(start, a.steps):
        seed = (
            i
            + (6718421 if a.measured_geometry else 109223)
            + (851299 if a.repeat_supervision else 0)
        )
        g = torch.Generator(device="cuda").manual_seed(seed)
        rng = np.random.default_rng(seed)
        kind = (
            "native",
            "optical",
            "materials",
            "flat",
            "paired",
            "native",
            "field",
            "materials",
            "teacher",
            "native",
            "optical",
            "flat",
        )[i % 12]
        cycle = i % 12
        if a.measured_geometry:
            # Draw physical optics and native sensor images at both training crop sizes.
            kind = (
                "native",
                "optical",
                "materials",
                "native",
                "paired",
                "native",
                "field",
                "materials",
                "flat",
                "native",
                "optical",
                "flat",
            )[cycle]
        wide_photo = a.measured_geometry and cycle in (3, 9)
        repeated = a.repeat_supervision and cycle in (2, 3, 7, 8, 9, 11)
        if repeated:
            b = draw_repeats(pool, i, a.batch, rng, g, kind)
        elif a.long_context and (kind in ("materials", "flat", "teacher") or wide_photo):
            kind = "native" if kind == "teacher" else kind
            b = draw_wide(pool, i, a.batch, rng, g, kind)
        elif kind == "materials":
            m = a.batch // 2
            scene = pool.sources.batch(i, m, rng)
            b = materials(
                scene, int(rng.choice([160, 192, 224])), g, PROFILES[int(rng.integers(3, 8))]
            )
        elif kind == "teacher":
            b = teacher_batch(teachers, index["files"][int(rng.integers(len(index["files"])))])
        else:
            b = pool.batch(
                i + (24487 if a.measured_geometry else 0), a.batch, seed=218721, material=kind
            )
        if kind not in ("paired", "teacher"):
            defective_sites(b, g, kind == "materials")
        teacher_cycle = (0, 2, 3, 5, 7, 8, 9) if a.measured_geometry else (2, 5, 8, 11)
        if a.long_context and cycle in teacher_cycle:
            optical = kind == "materials" or (
                kind == "native" and bool((b["truth_field"].abs().amax() > 0.05).item())
            )
            b["teacher"] = teach(mentors["optical" if optical else "quality"], b, optical=optical)
        z, aux = predict(model, b)
        loss = objective(z, aux, b, i, a.steps)
        if repeated:
            loss = loss + 1.1 * repeat_loss(z, b, materials=kind == "materials")
        if a.measured_geometry and "teacher" in b:
            loss = loss + 1.5 * teacher_residual_loss(z, b)
        if a.measured_geometry and cycle == 6:
            scene = pool.sources.batch(i + 79159, a.batch // 2, rng)
            loss = loss + 0.8 * pair_loss(
                model.lens, scene, 144, g, PROFILES[int(rng.integers(len(PROFILES)))]
            )
        if a.long_context and b["mask"] is None:
            loss = loss + (0.75 if kind in ("flat", "materials") else 0.23) * opponent_loss(z, b)
        if b["mask"] is None:
            loss = loss + 1.15 * F.smooth_l1_loss(
                aux["blur"], b["sigma"][:, :, None, None].expand_as(aux["blur"]), beta=0.12
            )
            loss = loss + 1.25 * lens_loss(model, b, g)
        if kind == "materials":
            loss = loss + 1.8 * response_loss(z, b)
        # On the identical native image, revealing a correct zero blur or CA
        # must preserve the restoration. Train on both availability states.
        if kind in ("native", "flat") and i % 3 == 0:
            alt = {
                **b,
                "field": b["truth_field"],
                "available": torch.ones_like(b["available"]),
                "blur_prior": b["sigma"],
            }
            missing = {
                **b,
                "field": torch.zeros_like(b["field"]),
                "available": torch.zeros_like(b["available"]),
                "blur_prior": torch.full_like(b["sigma"], -1),
            }
            zb, _ = predict(model, missing)
            with torch.no_grad():
                za, _ = predict(ema, alt)
            target = signed_gat(b["target"], b["shot"], b["read"])
            reliability = 0.008 / (0.008 + (za - target).abs())
            e = (zb - za)[..., 8:-8, 8:-8]
            loss = (
                loss
                + 0.55
                * torch.log1p(
                    (e.square() * reliability[..., 8:-8, 8:-8]).mean((1, 2, 3)) / 0.007**2
                ).mean()
            )
        f = min(1, (i + 1) / 100) * (0.22 + 0.78 * (1 + math.cos(math.pi * i / a.steps)) / 2)
        opt.param_groups[0]["lr"] = 2.3e-5 * f
        opt.param_groups[1]["lr"] = 2.2e-4 * f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        tie_phase_dc(model)
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), [p.detach() for p in model.parameters()], 0.0045
            )
        step = i + 1
        counts[kind] = counts.get(kind, 0) + len(z)
        if step % 100 == 0 or step == 1:
            print(
                json.dumps(
                    dict(
                        step=step,
                        domain=kind,
                        loss=float(loss.detach()),
                        seconds=elapsed + time.monotonic() - tick,
                        examples=sum(counts.values()),
                    )
                ),
                flush=True,
            )
        if a.benchmark_steps and step >= a.benchmark_steps:
            torch.cuda.synchronize()
            print(
                "measured training benchmark",
                json.dumps(
                    dict(
                        updates=step,
                        seconds=time.monotonic() - tick,
                        examples=sum(counts.values()),
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                        device=torch.cuda.get_device_name(),
                    )
                ),
                flush=True,
            )
            return
        if step % 500 == 0 or step in (a.steps, a.until):
            experiment = (
                "unified-physics-wide-v4" if a.long_context else "unified-physics-calibrated-v3"
            )
            geometry = {}
            if a.measured_geometry:
                experiment = "unified-physics-geometry-v5"
                geometry = {"blind_geometry": "bayer-gradients"}
            if a.repeat_supervision:
                experiment = "unified-physics-repeats-v6"
            rec = dict(
                experiment=experiment,
                **geometry,
                parent=parent,
                parent_state_sha256=state_hash,
                trainer=sha(Path(__file__)),
                model=sha(Path("src/demosaic/unified_gat.py")),
                budget=a.steps,
                updates=step,
                seconds=elapsed + time.monotonic() - tick,
                counts=counts,
                examples=sum(counts.values()),
                weights="EMA",
                parameters=sum(t.numel() for t in model.parameters()),
                teachers=sha(teachers / "index.json"),
                banks=[sha(p / "bank.json") for p in a.banks],
                native_bank=sha(a.native_bank / "bank.json") if a.native_bank else None,
            )
            torch.save(
                dict(
                    **rec, raw=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict()
                ),
                out / "resume.tmp",
            )
            os.replace(out / "resume.tmp", resume)
            if step in (500, 2000, 6000, 10000, a.steps):
                path = out / f"ema-{step:06}.safetensors"
                save_file(
                    {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
                    path,
                    metadata=dict(
                        architecture="UnifiedPhysicsGAT",
                        coordinates="noise-scaled",
                        weights="EMA",
                        step=str(step),
                        donor=index["quality_sha256"],
                        parent=parent,
                        **geometry,
                    ),
                )
            if step == a.steps:
                (out / "training.json").write_text(
                    json.dumps({**rec, "checkpoint_sha256": sha(path)}, indent=2) + "\n"
                )
            if step == a.until:
                return


if __name__ == "__main__":
    main()
