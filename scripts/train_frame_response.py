"""Compare a single change in material supervision or bottleneck on a shared optimizer trajectory."""

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from demosaic.unified_frame import FrameUnifiedGAT
from fixed_qualitative import sha
from train_unified_frame import DONOR, frame_optimizer, restoration_loss, update_frame
from unified_factorial_training import factorial_materials
from unified_frame_training import SourceEpoch, draw_frame_batch
from unified_training_data import PROFILES, PhysicsBatches
from unified_wide_training import load_teachers


def initialize_spectrum(raw, ema, opt, state):
    """Transfer raw weights, EMA and Adam state by name, replacing only the attention block."""
    original = FrameUnifiedGAT()
    original_optimizer = frame_optimizer(original)
    names = {id(p): name for name, p in original.named_parameters()}
    moments = {}
    for group, saved in zip(
        original_optimizer.param_groups, state["optimizer"]["param_groups"], strict=True
    ):
        for parameter, index in zip(group["params"], saved["params"], strict=True):
            moments[names[id(parameter)]] = state["optimizer"]["state"][index]
    for model, key in ((raw, "raw"), (ema, "ema")):
        shared = {
            name: p
            for name, p in state[key].items()
            if not name.startswith("backbone.m_body.nonlocal.")
        }
        missing, extra = model.load_state_dict(shared, strict=False)
        if missing != ["spectrum.projection.weight"] or extra:
            raise ValueError("Unmatched shared weights in spectrum handoff")
    names = {id(p): name for name, p in raw.named_parameters()}
    transferred = opt.state_dict()
    for group, saved in zip(opt.param_groups, transferred["param_groups"], strict=True):
        for parameter, index in zip(group["params"], saved["params"], strict=True):
            name = names[id(parameter)]
            if name == "spectrum.projection.weight":
                continue
            if moments[name]["exp_avg"].shape != parameter.shape:
                raise ValueError(f"Unexpected optimizer moment for {name}")
            transferred["state"][index] = moments[name]
    opt.load_state_dict(transferred)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("parent_state", type=Path)
    p.add_argument("--parent-sha", required=True)
    p.add_argument(
        "--intervention", choices=("finite-materials", "green-spectrum"), default="finite-materials"
    )
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--benchmark-steps", type=int)
    p.add_argument("--bank-root", type=Path, default=Path(".cache/unified-gat-v1"))
    a = p.parse_args()
    if sha(a.parent_state) != a.parent_sha:
        raise ValueError("Parent state checksum mismatch")
    torch.manual_seed(519781)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    parent = torch.load(a.parent_state, map_location="cpu", mmap=True, weights_only=True)
    if (
        parent["experiment"] != "unified-frame-v7"
        or parent["batch"] != 8
        or parent["teacher"] != DONOR
    ):
        raise ValueError("Expected the frame-model training state")
    spectrum = a.intervention == "green-spectrum"
    bottleneck = "green-spectrum" if spectrum else "attention"
    if parent["updates"] + a.updates > parent["budget"]:
        raise ValueError("The intervention exceeds the parent trajectory's training budget")
    raw = FrameUnifiedGAT(bottleneck).cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(raw).eval().requires_grad_(False)
    opt = frame_optimizer(raw)
    a.out.mkdir(exist_ok=True, parents=True)
    srcs = {
        key: sha(
            Path(
                "src/demosaic"
                if key
                in (
                    "unified_frame.py",
                    "frame_geometry.py",
                    "unified_gat.py",
                    "pretrained_rgb.py",
                    "ca_optics.py",
                )
                else "scripts"
            )
            / key
        )
        for key in parent["sources"]
    }
    srcs.update(
        {
            k: sha(Path("scripts") / k)
            for k in ["train_frame_response.py", "unified_factorial_training.py"]
        }
    )
    if spectrum:
        srcs["green_spectrum.py"] = sha(Path("src/demosaic/green_spectrum.py"))
    binding = hashlib.sha256(json.dumps(srcs, sort_keys=True).encode()).hexdigest()
    resume = a.out / "resume.pt"
    state = (
        torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if resume.exists()
        else parent
    )
    if resume.exists() and (state["binding"], state["parent_state_sha256"], state["budget"]) != (
        binding,
        a.parent_sha,
        a.updates,
    ):
        raise ValueError("Incompatible response-study resume")
    if resume.exists() and state.get("intervention", "finite-materials") != a.intervention:
        raise ValueError("Cannot resume a different training intervention")
    if spectrum and not resume.exists():
        initialize_spectrum(raw, ema, opt, state)
    else:
        raw.load_state_dict(state["raw"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
    first = parent["updates"]
    start = state["updates"] if resume.exists() else 0
    elapsed = state["seconds"] if resume.exists() else 0.0
    scheduled = parent["budget"]
    batch = parent["batch"]
    counts = state["counts"].copy() if resume.exists() else {}
    meta = dict(
        parent_state_sha256=a.parent_sha,
        parent_updates=first,
        teacher=DONOR,
        parent_binding=parent["binding"],
        binding=binding,
        experiment="unified-frame-spectrum-v9" if spectrum else "unified-frame-factorial-v8",
        intervention=a.intervention,
        bottleneck=bottleneck,
        budget=a.updates,
        batch=batch,
        parameters=sum(t.numel() for t in raw.parameters()),
        sources=srcs,
        banks=parent["banks"],
        native_bank=parent["native_bank"],
        measured_bank=parent["measured_bank"],
        scheduled_trajectory_budget=scheduled,
    )
    del state, parent
    banks = [a.bank_root / "compact-bank0", a.bank_root / "compact-bank2"]
    assert [sha(b / "bank.json") for b in banks] == meta["banks"] and sha(
        a.bank_root / "native96/bank.json"
    ) == meta["native_bank"]
    pool = PhysicsBatches(banks, a.bank_root / "pairs", True, a.bank_root / "native96")
    epoch = SourceEpoch(a.bank_root / "native96")
    mentors = load_teachers()
    print(json.dumps({k: v for k, v in meta.items() if k != "sources"}), flush=True)
    limit = a.benchmark_steps or a.updates
    tick = time.monotonic()
    for j in range(start, limit):
        i = first + j
        seed = 11713687 + i
        rng = np.random.default_rng(seed)
        g = torch.Generator(device="cuda").manual_seed(seed)
        if not spectrum and i % 16 in (3, 11):
            scene = pool.sources.batch(i + 46271, batch // 4, rng)
            b = factorial_materials(
                scene, int(rng.choice([224, 256, 320])), g, PROFILES[int(rng.integers(3, 8))]
            )
            domain = "factorial materials"
        else:
            b, domain = draw_frame_batch(pool, epoch, i, batch, rng, g)
        loss = restoration_loss(raw, mentors, b, domain, i, scheduled, g)
        update_frame(raw, ema, opt, loss, i, scheduled)
        step = j + 1
        counts[domain] = counts.get(domain, 0) + batch
        if step == 1 or step % 100 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        trajectory=first + step,
                        loss=float(loss.detach()),
                        domain=domain,
                        seconds=elapsed + time.monotonic() - tick,
                    )
                ),
                flush=True,
            )
        if a.benchmark_steps and step == limit:
            torch.cuda.synchronize()
            (a.out / "benchmark.json").write_text(
                json.dumps(
                    dict(
                        steps=step,
                        seconds=time.monotonic() - tick,
                        device=torch.cuda.get_device_name(),
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                    ),
                    indent=2,
                )
            )
            return
        if step % 500 == 0 or step == a.updates:
            torch.cuda.synchronize()
            rec = dict(
                **meta,
                updates=step,
                trajectory_step=first + step,
                seconds=elapsed + time.monotonic() - tick,
                examples=sum(counts.values()),
                counts=counts.copy(),
                weights="EMA",
            )
            torch.save(
                dict(**rec, raw=raw.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict()),
                a.out / "state.tmp",
            )
            os.replace(a.out / "state.tmp", resume)
            if step == a.updates:
                file = a.out / "final-fp32.safetensors"
                weights = {k: v.cpu().contiguous() for k, v in ema.state_dict().items()}
                extra = dict(
                    architecture="FrameUnifiedGAT",
                    bottleneck=bottleneck,
                    coordinates="noise-anchored",
                    blind_geometry="sensor-frame-radial",
                    weights="EMA",
                    step=str(step),
                    donor=DONOR,
                    parent_state_sha256=a.parent_sha,
                )
                save_file(weights, file, metadata=extra)
                rec["checkpoint_sha256"] = sha(file)
                (a.out / "training-fp32.json").write_text(json.dumps(rec, indent=2) + "\n")
                stem = "spectrum" if spectrum else "factorial"
                out = a.out / f"unified-gat-{stem}.safetensors"
                extra.update(source_fp32_ema_sha256=rec["checkpoint_sha256"], storage="FP16")
                save_file({k: v.half() for k, v in weights.items()}, out, metadata=extra)
                rec.update(
                    fp32_checkpoint_sha256=rec["checkpoint_sha256"],
                    checkpoint_sha256=sha(out),
                    export="FP16-storage EMA, promoted to FP32 on load",
                )
                (a.out / "training.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
