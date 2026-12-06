"""Train the full-resolution, teacher-initialized, detector-conditioned signed-GAT network."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from fixed_qualitative import sha
from unified_training_data import (
    PhysicsBatches,
    predict,
    teacher_batch,
    reconstruction_loss,
    photographic_loss,
    optical_detail_loss,
    flat_residual_loss,
    spectral_error,
)

from demosaic.sensor_optics import DetectorGrid
from demosaic.unified_gat import UnifiedGAT, signed_gat
from demosaic.release_models import mode_digest

EXPERIMENT = "unified-physics-v2"
ARCHITECTURE = "UnifiedPhysicsGAT"
SEED = 727313


def reblur(rgb, sigma):
    b, c, h, w = rgb.shape
    axis = torch.arange(-6, 7, device=rgb.device)
    kernel = (-0.5 * (axis / sigma.reshape(-1, 1).clamp_min(0.025)).square()).softmax(-1)
    x = rgb.reshape(1, b * c, h, w)
    x = F.conv2d(F.pad(x, (6, 6, 0, 0), mode="replicate"), kernel[:, None, None, :], groups=b * c)
    return F.conv2d(
        F.pad(x, (0, 0, 6, 6), mode="replicate"), kernel[:, None, :, None], groups=b * c
    ).reshape_as(rgb)


def censored_loss(predicted, b):
    cutoff = b.get("saturation_cutoff", b.get("white_cutoff", 1 - 0.5 / 65535))
    mask = (b["raw"] >= b.get("saturation_cutoff", 1 - 1e-6))[..., 4:-4, 4:-4]
    if not mask.any():
        return predicted.sum() * 0
    mean = DetectorGrid(b["raw"], b["colors"], b["truth_field"]).project(
        reblur(predicted, b["sigma"])
    )[..., 4:-4, 4:-4]
    shot, read = [b[k][:, None, None, None] for k in ("shot", "read")]
    variance = shot * mean.detach().clamp_min(0) + read
    # At white the Poisson count is large. log_ndtr evaluates the right tail stably.
    z = (mean - cutoff) / variance.clamp_min(1e-10).sqrt()
    t = (-z).clamp_min(8.0)
    # The asymptotic normal tail retains finite gradients even for thousands of sigma.
    far_tail = (
        0.5 * t.square()
        + t.log()
        + 0.5 * math.log(2 * math.pi)
        - torch.log1p(-t.reciprocal().square() + 3 * t.pow(-4))
    )
    tail = torch.where(z < -8, far_tail, -torch.special.log_ndtr(z.clamp_min(-8)))
    adc = (cutoff - mean).clamp_min(0).square() / 0.002**2
    penalty = torch.where(variance > 0, tail, adc)
    return torch.log1p((penalty * mask).sum() / mask.sum())


def objective(z, aux, b, step, teach_until):
    shot, read = b["shot"], b["read"]
    target = b["target"]
    domain = b["domain"]
    loss = reconstruction_loss(z, target, shot, read, b["mask"])
    truth_gat = signed_gat(target, shot, read)
    if b["mask"] is None:
        loss += 0.55 * photographic_loss(
            z,
            target,
            b["wb"],
            b["matrix"],
            b["colors"],
            shot[:, None, None, None],
            read[:, None, None, None],
            domain in ("native", "flat"),
        )
        loss += 0.15 * optical_detail_loss(z, target, shot, read)
        observable = (
            (target[..., 2:, 2:] - target[..., :-2, :-2]).abs().mean((1, 2, 3), keepdim=True)
        )
        strength = (observable / (observable + 0.003)).detach()
        flow_loss = (
            strength * F.smooth_l1_loss(aux["field"], b["truth_field"], beta=0.3, reduction="none")
        ).mean()
        # Identical sensor readings with different supplied PSFs cannot identify a blind label.
        blur_loss = (
            0
            if b.get("shared_psf")
            else F.smooth_l1_loss(aux["blur"].mean((-2, -1)), b["sigma"], beta=0.15)
        )
        loss += 0.8 * flow_loss + 0.24 * blur_loss
        loss += 0.07 * censored_loss(signed_gat(z, shot, read, inverse=True), b)
    if domain in ("wire", "intervention"):
        loss += 1.0 * spectral_error(z, truth_gat)
        if domain == "intervention":
            x, y = z.chunk(2)
            u, v = truth_gat.chunk(2)
            loss += 1.2 * spectral_error(y - x, v - u)
    if domain == "flat":
        loss += 0.65 * flat_residual_loss(
            z, target, shot[:, None, None, None], read[:, None, None, None]
        )
    if "teacher" in b and step < teach_until:
        reference = signed_gat(b["teacher"], shot, read)
        cut = (..., slice(8, -8), slice(8, -8))
        # Give more weight to teacher pixels supported by the independent exact target.
        weight = (0.008 / (0.008 + (reference - truth_gat).detach().abs()))[cut]
        loss += (
            (1 - step / teach_until)
            * 1.2
            * torch.log1p((weight * ((z - reference)[cut] / 0.008).square()).mean())
        )
    return loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--banks",
        type=Path,
        nargs="+",
        default=[Path(".cache/ca-direct-v1/bank0"), Path(".cache/unified-gat-v1/bank2")],
    )
    p.add_argument("--native-bank", type=Path)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--pairs", type=Path, default=Path(".cache/unified-gat-v1/pairs"))
    p.add_argument("--teachers", type=Path, default=Path(".cache/unified-physics-v2/teachers"))
    p.add_argument("--donor", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--until", type=int)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument(
        "--initialization", type=Path, help="Hash-bound fitted teacher initialization receipt"
    )
    p.add_argument("--handoff", type=Path)
    p.add_argument("--handoff-sha256")
    args = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    teacher_index = json.loads((args.teachers / "index.json").read_text())
    if (
        teacher_index["quality_sha256"] != mode_digest("quality")
        or teacher_index["optical_sha256"]
        != "9e4d1a551566b1cd1467dc25426bd9cfff99443c9173790727b88805aab3ef79"
    ):
        raise ValueError("Changed distillation teacher")
    pool = PhysicsBatches(args.banks, args.pairs, args.compact, args.native_bank)
    model = UnifiedGAT().cuda().to(memory_format=torch.channels_last)
    special = (
        list(model.lens.parameters())
        + list(model.condition.parameters())
        + list(model.backbone.m_tail.parameters())
    )
    ids = {id(v) for v in special}
    hidden = [v for v in model.parameters() if id(v) not in ids]
    opt = torch.optim.AdamW(
        [{"params": hidden}, {"params": special}], lr=2e-5, weight_decay=0.0001, fused=True
    )
    receipt = dict(
        architecture=ARCHITECTURE,
        model=sha(Path("src/demosaic/unified_gat.py")),
        trainer=sha(Path(__file__)),
        source_split=sha(Path("configs/ca-corpus.json")),
        teachers=sha(args.teachers / "index.json"),
        banks=[sha(b / "bank.json") for b in args.banks],
        native_bank=sha(args.native_bank / "bank.json") if args.native_bank else None,
        batch=args.batch_size,
        steps=args.steps,
        optimizer="AdamW",
        seed=SEED,
        paired=sha(args.pairs / "index.json"),
    )
    start = 0
    elapsed = 0
    counts = {}
    history = []
    tick = time.monotonic()
    resume = out / "resume.pt"
    if resume.exists() or args.handoff:
        f = resume if resume.exists() else args.handoff
        if f == args.handoff and sha(f) != args.handoff_sha256:
            raise ValueError("Training state SHA256 mismatch")
        state = torch.load(f, weights_only=True, map_location="cpu")
        if state["config"] != receipt and (
            f == resume
            or any(
                state["config"][k] != receipt[k]
                for k in ("architecture", "model", "trainer", "source_split", "teachers", "steps")
            )
        ):
            raise ValueError("Incompatible continuation")
        model.load_state_dict(state["raw"])
        ema = copy.deepcopy(model)
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        start, elapsed, counts, history, warm = (
            state[k] for k in ("step", "seconds", "counts", "history", "warm_start")
        )
        del state
    else:
        initialization = args.initialization
        if initialization is None:
            from initialize_unified_teacher import fit_teacher

            initialization = fit_teacher(out / "teacher-init", args.teachers, args.donor)
        warm = json.loads(initialization.read_text())
        source = initialization.parent / warm["filename"]
        if (
            sha(source) != warm["sha256"]
            or warm["teachers"] != receipt["teachers"]
            or warm["teacher_sha256"] != mode_digest("quality")
            or warm["model"] != receipt["model"]
        ):
            raise ValueError("Teacher initialization provenance differs")
        model.load_state_dict(load_file(source))
        ema = copy.deepcopy(model)
        print("fitted warm start", warm, flush=True)
        save_file(
            {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
            out / "initial.safetensors",
            metadata={
                "architecture": ARCHITECTURE,
                "coordinates": "noise-scaled",
                "weights": "EMA",
                "step": "0",
                "donor": warm["teacher_sha256"],
                "initialization": "DRUNet transfer and teacher residual fit",
            },
        )
    ema.requires_grad_(False).eval()
    avg = list(ema.parameters())
    params = list(model.parameters())
    teach_until = max(1, args.steps // 2)
    stop = args.until or args.steps
    if not start < stop <= args.steps:
        raise ValueError("Invalid update budget")
    for i in range(start, stop):
        if i < teach_until and i % 4 == 0:
            rng = np.random.default_rng(i + SEED)
            b = teacher_batch(
                args.teachers, teacher_index["files"][rng.integers(len(teacher_index["files"]))]
            )
            label = "distillation/" + b["domain"]
        else:
            b = pool.batch(i, args.batch_size)
            label = b["domain"]
        z, aux = predict(model, b)
        loss = objective(z, aux, b, i, teach_until)
        lr = min(1, (i + 1) / 160) * (0.12 + 0.88 * (1 + math.cos(math.pi * i / args.steps)) / 2)
        opt.param_groups[0]["lr"] = 2e-5 * lr
        opt.param_groups[1]["lr"] = 0.00025 * lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
        except RuntimeError as exc:
            bad = [
                k
                for k, v in model.named_parameters()
                if v.grad is not None and not torch.isfinite(v.grad).all()
            ]
            raise RuntimeError(
                f"Update {i + 1} ({label}), loss={float(loss.detach())}; nonfinite gradients in {bad[:8]}"
            ) from exc
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, [v.detach() for v in params], max(0.003, 1 / (i + 1)))
        step = i + 1
        counts[label] = counts.get(label, 0) + len(z)
        if step in (1, 16, 64) or step % 100 == 0 or step == stop:
            rec = dict(
                step=step,
                domain=label,
                loss=float(loss.detach()),
                seconds=elapsed + time.monotonic() - tick,
                examples=sum(counts.values()),
            )
            history.append(rec)
            print(json.dumps(rec), flush=True)
        if step % 500 == 0 or step == stop:
            state = dict(
                step=step,
                seconds=history[-1]["seconds"],
                config=receipt,
                counts=counts,
                history=history,
                warm_start=warm,
                raw=model.state_dict(),
                ema=ema.state_dict(),
                optimizer=opt.state_dict(),
            )
            torch.save(state, resume.with_suffix(".tmp"))
            os.replace(resume.with_suffix(".tmp"), resume)
            f = out / f"ema-{step:06}.safetensors"
            tmp = f.with_suffix(".tmp")
            save_file(
                {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
                tmp,
                metadata={
                    "architecture": ARCHITECTURE,
                    "coordinates": "noise-scaled",
                    "weights": "EMA",
                    "step": str(step),
                    "donor": warm["teacher_sha256"],
                    "initialization": "DRUNet transfer and teacher residual fit",
                },
            )
            os.replace(tmp, f)
    if stop == args.steps:
        result = dict(
            experiment=EXPERIMENT,
            parent="Quality DRUNet warm start",
            weights="EMA",
            parameters=sum(v.numel() for v in params),
            updates=stop,
            examples=sum(counts.values()),
            seconds=history[-1]["seconds"],
            counts=counts,
            history=history,
            config=receipt,
            warm_start=warm,
            checkpoint_sha256=sha(f),
        )
        (out / "training.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
