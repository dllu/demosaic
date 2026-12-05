"""Train the phase-shared sensor-frame DRUNet end to end from verified teacher weights."""

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from demosaic.unified_frame import FrameUnifiedGAT
from fixed_qualitative import sha
from train_unified_gat import objective
from train_unified_materials import response_loss
from unified_frame_training import SourceEpoch, calibrate_adc, draw_frame_batch, highlight_loss
from unified_repeat_training import repeat_loss
from unified_training_data import PhysicsBatches
from unified_wide_training import load_teachers, opponent_loss, teach, teacher_residual_loss

EXPERIMENT = "unified-frame-v7"
BACKBONE_PARENT = "7e51b14f842fe3caeaf57da081f399c76734365388785f84c0732ecc97fb5b2a"
LENS_PARENT = "0932c0d597ae4b2a9ee1feb9496aba1511de997dd43eb619df3e8f81a6d60f4a"
DONOR = "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09"


def initialize(model, trunk, lens):
    if sha(trunk) != BACKBONE_PARENT or sha(lens) != LENS_PARENT:
        raise ValueError("The trunk or lens differs from the bound FP32 EMA")
    params = {k: v for k, v in load_file(trunk).items() if k.startswith("backbone.")}
    params.update({k: v for k, v in load_file(lens).items() if k.startswith("lens.")})
    missing, unexpected = model.load_state_dict(params, strict=False)
    if unexpected or any(
        not name.startswith(("backbone.m_body.nonlocal.", "condition.", "stem.", "metadata."))
        for name in missing
    ):
        raise ValueError(f"Unexpected warm-start mismatch: {missing}, {unexpected}")
    return sum(v.numel() for v in params.values())


def restoration_loss(model, mentors, b, domain, i, budget, gen):
    repeated = domain.startswith("repeat ")
    material = domain == "repeat materials"
    calibrate_adc(
        b,
        gen,
        repeat_material=material,
        repeated=repeated,
        states=4 if domain == "factorial materials" else 1,
    )
    if i % 16 in (0, 2, 3, 6, 7, 9, 10, 11, 13, 15):
        optical = domain in (
            "optical",
            "shared optics",
            "repeat materials",
            "factorial materials",
            "dark scene and lamps",
        )
        b["teacher"] = teach(mentors["optical" if optical else "quality"], b, optical=optical)
    model.set_noise(b["shot"], b["read"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z, aux = model(
            b["raw"],
            None,
            b["colors"],
            b["wb"],
            b["matrix"],
            lens_offsets=b["field"],
            prior_present=b["available"],
            blur_sigma=b["blur_prior"],
            sensor_frame=b.get("sensor_frame"),
            shared_frame=b.get("shared_frame", False),
            saturation_cutoff=b["saturation_cutoff"],
            return_gat=True,
            return_aux=True,
        )
    loss = objective(z, aux, b, i, budget // 2)
    if b["mask"] is None:
        loss = loss + 0.45 * opponent_loss(z, b) + 2.0 * highlight_loss(z, b)
    if repeated:
        loss = loss + 0.9 * repeat_loss(z, b, materials=material)
    if material:
        loss = loss + 1.8 * response_loss(z, b)
    if "teacher" in b:
        loss = loss + (1.25 - 0.75 * min(1, i / (budget * 0.65))) * teacher_residual_loss(z, b)
    # Batch supervision for shared optics covers multiple positions on one simulated sensor.
    if domain == "shared optics":
        loss = loss + 2.0 * torch.nn.functional.smooth_l1_loss(
            aux["field"], b["truth_field"], beta=0.18
        )
    if domain == "factorial materials":
        from unified_factorial_training import coherent_loss

        loss = loss + 8.0 * coherent_loss(z, b)
    return loss


def frame_optimizer(model):
    new_ids = {
        id(v)
        for n, v in model.named_parameters()
        if n.startswith(
            ("backbone.m_body.nonlocal.", "spectrum.", "stem.", "condition.", "metadata.", "lens.")
        )
    }
    return torch.optim.AdamW(
        [
            {"params": [v for v in model.parameters() if id(v) not in new_ids]},
            {"params": [v for v in model.parameters() if id(v) in new_ids]},
        ],
        fused=True,
    )


def update_frame(model, ema, opt, loss, i, budget):
    schedule = min((i + 1) / 400, 1) * (0.12 + 0.88 * (1 + math.cos(math.pi * i / budget)) / 2)
    opt.param_groups[0]["lr"] = 3.3e-5 * schedule
    opt.param_groups[1]["lr"] = 1.6e-4 * schedule
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(
            list(ema.parameters()), [v.detach() for v in model.parameters()], 0.004
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--trunk", type=Path, required=True)
    p.add_argument("--lens", type=Path, required=True)
    p.add_argument("--bank-root", type=Path, default=Path(".cache/unified-gat-v1"))
    p.add_argument("--steps", type=int, default=64000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--until", type=int)
    p.add_argument("--benchmark-steps", type=int)
    a = p.parse_args()
    if a.batch < 4 or a.batch % 4 or a.steps < 1:
        p.error("Use a positive update budget and a multiple-of-four batch")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(519781)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = FrameUnifiedGAT().cuda().to(memory_format=torch.channels_last)
    transferred = initialize(model, a.trunk, a.lens)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    banks = [a.bank_root / "compact-bank0", a.bank_root / "compact-bank2"]
    pool = PhysicsBatches(banks, a.bank_root / "pairs", True, a.bank_root / "native96")
    epoch = SourceEpoch(a.bank_root / "native96")
    fingerprint = {
        p.name: sha(p)
        for p in [
            Path(__file__),
            Path("scripts/unified_frame_training.py"),
            Path("scripts/unified_repeat_training.py"),
            Path("scripts/unified_training_optics.py"),
            Path("scripts/unified_training_data.py"),
            Path("scripts/train_unified_gat.py"),
            Path("scripts/train_unified_materials.py"),
            Path("scripts/unified_wide_training.py"),
            Path("src/demosaic/frame_geometry.py"),
            Path("src/demosaic/unified_frame.py"),
            Path("src/demosaic/unified_gat.py"),
            Path("src/demosaic/pretrained_rgb.py"),
            Path("src/demosaic/ca_optics.py"),
        ]
    }
    binding = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    opt = frame_optimizer(model)
    mentors = load_teachers()
    state_path = out / "resume.pt"
    start = 0
    elapsed = 0.0
    counts = {}
    if state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
        if (s["binding"], s["budget"], s["batch"]) != (binding, a.steps, a.batch):
            raise ValueError("Training sources, batch or scheduled budget changed")
        model.load_state_dict(s["raw"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["optimizer"])
        start, elapsed, counts = s["updates"], s["seconds"], s["counts"]
        del s
    steps = a.benchmark_steps or a.until or a.steps
    if not start < steps <= a.steps:
        raise ValueError("No requested updates remain in the frozen schedule")
    base = dict(
        experiment=EXPERIMENT,
        parent=BACKBONE_PARENT,
        lens_parent=LENS_PARENT,
        teacher=DONOR,
        sources=fingerprint,
        binding=binding,
        budget=a.steps,
        batch=a.batch,
        parameters=sum(v.numel() for v in model.parameters()),
        transferred_parameters=transferred,
        native_bank=sha(a.bank_root / "native96/bank.json"),
        banks=[sha(bank / "bank.json") for bank in banks],
        measured_bank=sha(a.bank_root / "pairs/index.json"),
    )
    print(json.dumps({k: v for k, v in base.items() if k != "sources"}), flush=True)
    tick = time.monotonic()
    for i in range(start, steps):
        seed = 11713687 + i
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        b, domain = draw_frame_batch(pool, epoch, i, a.batch, rng, gen)
        loss = restoration_loss(model, mentors, b, domain, i, a.steps, gen)
        update_frame(model, ema, opt, loss, i, a.steps)
        step = i + 1
        counts[domain] = counts.get(domain, 0) + len(b["raw"])
        if step % 100 == 0 or step == 1:
            print(
                json.dumps(
                    dict(
                        step=step,
                        domain=domain,
                        loss=float(loss.detach()),
                        seconds=elapsed + time.monotonic() - tick,
                        examples=sum(counts.values()),
                    )
                ),
                flush=True,
            )
        if a.benchmark_steps and step == steps:
            torch.cuda.synchronize()
            perf = dict(
                updates=step - start,
                examples=(step - start) * a.batch,
                seconds=time.monotonic() - tick,
                peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                device=torch.cuda.get_device_name(),
            )
            (out / "benchmark.json").write_text(json.dumps(perf, indent=2) + "\n")
            print("measured training benchmark", json.dumps(perf), flush=True)
            return
        if step % 1000 == 0 or step == steps:
            torch.cuda.synchronize()
            seconds = elapsed + time.monotonic() - tick
            rec = dict(
                **base,
                updates=step,
                seconds=seconds,
                counts=counts.copy(),
                examples=sum(counts.values()),
                weights="EMA",
            )
            rec["complete_native_passes"] = counts.get("photo", 0) // epoch.count
            torch.save(
                dict(
                    **rec, raw=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict()
                ),
                out / "state.tmp",
            )
            os.replace(out / "state.tmp", state_path)
            if step % 8000 == 0 or step == steps:
                file = out / f"ema-{step:06d}.safetensors"
                meta = dict(
                    architecture="FrameUnifiedGAT",
                    coordinates="noise-anchored",
                    blind_geometry="sensor-frame-radial",
                    weights="EMA",
                    step=str(step),
                    donor=DONOR,
                    parent=BACKBONE_PARENT,
                    lens_parent=LENS_PARENT,
                )
                save_file(
                    {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
                    str(file) + ".tmp",
                    metadata=meta,
                )
                os.replace(str(file) + ".tmp", file)
                rec["checkpoint_sha256"] = sha(file)
                (out / "training.tmp").write_text(json.dumps(rec, indent=2) + "\n")
                os.replace(out / "training.tmp", out / "training.json")


if __name__ == "__main__":
    main()
