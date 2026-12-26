"""Resumable local GB10 stage-one training of a native sensor backbone."""

import argparse
import copy
import fcntl
import json
import math
import os
import re
import signal
import sys
import tarfile
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
from backbone_training_data import DOMAINS, SEED, StageOne
from benchmark_sensor_backbones import ROOT, WEIGHTS, digest, initialize
from naf_sensor_training import measured_loss
from safetensors.torch import load_file, save_file
from unified_frame_training import highlight_loss

from demosaic.backbones.native_nafnet import NAFBlock
from demosaic.backbones.native_warm import configure
from demosaic.backbones.restormer import Block, FeedForward
from demosaic.color import render
from demosaic.unified_backbone import DONORS
from demosaic.unified_gat import signed_gat


def compile_blocks(model, *, strict_casts=False, gated_only=False, ffn_only=False):
    # Keep generated code local. Module.compile preserves parameter identities and state keys.
    for name, directory in (
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TMPDIR", "tmp"),
    ):
        target = (ROOT / directory).resolve()
        target.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(target))
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "3")
    torch._dynamo.config.recompile_limit = 40
    if strict_casts:
        from torch._inductor import config

        config.emulate_precision_casts = True
        config.eager_numerics.division_rounding = True
    selected = (NAFBlock, Block)
    if ffn_only:
        selected = (FeedForward,)
    elif gated_only:
        selected = (NAFBlock,)
    for layer in model.backbone.modules():
        if isinstance(layer, selected):
            layer.compile(fullgraph=True, dynamic=False)


def kernel_policy(family):
    folder = Path("docs/results/v11-backbone-gate0")
    evidence = []
    for policy in ("gated", "ffn", "strict", "default"):
        suffix = "" if policy == "default" else f"-{policy}"
        path = folder / f"{family}-training-kernels{suffix}.json"
        if not path.is_file():
            continue
        binding = json.loads(path.read_text())
        if "use_compiled" not in binding:
            continue
        evidence.append({"benchmark": str(path), "sha256": digest(path)})
        if (
            binding.get("use_compiled") is True
            and binding["family"] == family
            and bool(binding.get("strict_casts")) == (policy == "strict")
            and bool(binding.get("gated_only")) == (policy == "gated")
            and bool(binding.get("ffn_only")) == (policy == "ffn")
            and binding["donor"] == DONORS[family]
            and binding["torch"] == str(torch.__version__)
            and binding["gpu"] == torch.cuda.get_device_name()
            and all(digest(src) == value for src, value in binding["block_implementation"].items())
        ):
            return {
                "compiled": True,
                "strict_casts": policy == "strict",
                "gated_only": policy == "gated",
                "ffn_only": policy == "ffn",
                "evidence": evidence,
            }
    return {"compiled": False, "evidence": evidence}


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def freeze_sources():
    # Include transitive local imports actually used to initialize this run.
    root = Path.cwd().resolve()
    paths = {Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and file.endswith(".py"):
            path = Path(file).resolve()
            if path.is_relative_to(root / "src") or path.is_relative_to(root / "scripts"):
                paths.add(path)
    hashes = {str(p.relative_to(root)): digest(p) for p in sorted(paths)}
    stamp = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    directory = ROOT / "frozen-sources"
    directory.mkdir(exist_ok=True)
    archive = directory / f"{stamp}.tar.xz"
    if not archive.exists():

        def write_archive(tmp):
            with tarfile.open(tmp, "w:xz") as output:
                for name in hashes:
                    output.add(root / name, arcname=name, recursive=False)

        atomic(archive, write_archive)
        atomic(
            archive.with_suffix(".json"),
            lambda p: p.write_text(json.dumps(hashes, indent=2) + "\n"),
        )
    return {"manifest": stamp, "archive": str(archive), "archive_sha256": digest(archive)}


def recover_log(path, step):
    if not path.exists():
        return
    committed, abandoned = [], []
    for line in path.read_bytes().splitlines(keepends=True):
        try:
            valid = json.loads(line)["step"] <= step
        except (ValueError, KeyError):
            valid = False
        (committed if valid else abandoned).append(line)
    if abandoned:
        data = b"".join(abandoned)
        suffix = sha256(data).hexdigest()[:12]
        path.with_name(f"interrupted-after-{step}-{suffix}.jsonl").write_bytes(data)
        atomic(path, lambda p: p.write_bytes(b"".join(committed)))


def objective(z, b, *, paired_weight=0.20):
    if b["mask"] is not None:
        return paired_weight * measured_loss(z, b)
    a, v = (b[k].reshape(-1, 1, 1, 1) for k in ("shot", "read"))
    cut = (..., slice(8, -8), slice(8, -8))
    target, pred = b["target"][cut], signed_gat(z[cut], a, v, inverse=True)
    diff = z[cut] - signed_gat(target, a, v)
    dims = (1, 2, 3)
    gat_scale = 0.006 + 0.5 * a.sqrt()
    gat = torch.log1p((diff / gat_scale).square().mean(dims)).mean()
    # Estimate the precision from the *observation*, never from the unknown
    # target or the prediction. Use one scale per patch, preserving local MSE.
    mean_observed = b["raw"].clamp(0, 1).mean(dims, keepdim=True)
    variance = a * mean_observed + v + 0.003**2
    linear = torch.log1p(((pred - target).square() / variance).mean(dims)).mean()
    display = render(pred, b["wb"], b["matrix"]) - render(target, b["wb"], b["matrix"])
    srgb = torch.log1p(display.square().mean(dims) / 0.0035**2).mean()
    return 0.10 * gat + 0.10 * linear + 0.12 * srgb + 0.025 * highlight_loss(z, b)


def forward_losses(model, batches):
    """Run independent sensor examples together, preserving the original loss reductions."""

    def joined(key):
        if len(batches) == 1:
            return batches[0][key]
        return torch.cat([b[key] for b in batches], dim=0)

    cutoff = batches[0]["saturation_cutoff"]
    if isinstance(cutoff, torch.Tensor):
        cutoff = joined("saturation_cutoff")
    model.set_noise(joined("shot"), joined("read"))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batches[0]["raw"].is_cuda):
        prediction = model(
            joined("raw"),
            None,
            joined("colors"),
            joined("wb"),
            joined("matrix"),
            saturation_cutoff=cutoff,
            return_gat=True,
        )
    groups = (prediction,) if len(batches) == 1 else prediction.split(len(batches[0]["raw"]))
    return prediction, [objective(z, b) for z, b in zip(groups, batches, strict=True)]


def warm_groups(model, head):
    params = {"trunk": [], "adapter": [], "rgb": []}
    head_params = {id(p) for p in head.parameters()}
    for name, p in model.named_parameters():
        if id(p) in head_params:
            group = "rgb"
        elif not name.startswith("backbone.") or (
            model.family == "nafx"
            and not name.startswith(("backbone.enc.3.", "backbone.dec.3.", "backbone.latent."))
        ):
            group = "adapter"
        else:
            group = "trunk"
        params[group].append(p)
    return [{"params": values, "group_name": name} for name, values in params.items() if values]


def group_lr(name, step, cosine_lr, warmup):
    multiplier, ramp = {"trunk": (1, warmup), "adapter": (4, 75), "rgb": (10, 25)}[name]
    # Let the established trunk rate take over after the new layers have learned their scale.
    multiplier = 1 + (multiplier - 1) * max(0.0, 1 - step / 4000)
    return cosine_lr * multiplier * min(1.0, step / ramp)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=WEIGHTS)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--until", type=int)
    ap.add_argument(
        "--slice-steps",
        type=int,
        help="Yield the GPU after this many updates, preserving AdamW and EMA",
    )
    ap.add_argument("--run-name", help="Independent checkpoint and optimizer directory")
    ap.add_argument(
        "--warm-start",
        action="store_true",
        help="Calibrated RGB head with separate new-layer and donor learning rates",
    )
    ap.add_argument("--naf-tail", choices=("tanh", "asinh"), default="tanh")
    ap.add_argument("--shallow-blocks", type=int, choices=(1, 2), default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--snapshot-every", type=int, default=2000)
    a = ap.parse_args()
    until = a.steps if a.until is None else a.until
    warmup = min(750, max(1, a.steps // 10))
    if min(a.save_every, a.snapshot_every) < 1:
        ap.error("Checkpoint intervals must be positive")
    if not (1 <= until <= a.steps and a.batch >= a.micro > 0 and a.batch % a.micro == 0):
        ap.error("Invalid schedule or batch dimensions")
    name = a.run_name or a.family
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or (
        a.slice_steps is not None and a.slice_steps < 1
    ):
        ap.error("Invalid run name or GPU slice size")
    if a.warm_start and name == a.family:
        ap.error("Use an independent run name for a different initialization")
    if not a.warm_start and (a.naf_tail != "tanh" or a.shallow_blocks != 1):
        ap.error("Nondefault architectures require a separate warm-start run")
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    model, calibration = initialize(a.family)
    configure(model, naf_tail=a.naf_tail, shallow_blocks=a.shallow_blocks)
    tail = model.backbone.ending if a.family == "nafnet" else model.backbone.output
    if a.warm_start:
        cal = ROOT / "warm-calibration" / f"{a.family}-{a.naf_tail}.json"
        headfit = json.loads(cal.read_text())
        weights = cal.with_suffix(".safetensors")
        if (
            headfit["family"] != a.family
            or headfit["naf_tail"] != a.naf_tail
            or headfit["weights_sha256"] != digest(weights)
        ):
            raise ValueError("Warm-start head binding differs")
        tail.load_state_dict(load_file(weights), strict=True)
    else:
        torch.nn.init.zeros_(tail.weight)
        if tail.bias is not None:
            torch.nn.init.zeros_(tail.bias)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        warm_groups(model, tail) if a.warm_start else model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.99),
        weight_decay=1e-4,
        fused=True,
    )
    src = StageOne()
    recipe = {
        "family": a.family,
        "donor": DONORS[a.family],
        "sources": src.sources,
        "seed": SEED,
        "steps": a.steps,
        "batch": a.batch,
        "micro": a.micro,
        "calibration": calibration,
        "ema_decay": 0.9995,
        "initialization": (
            "X-Restormer deep encoder, decoder and latent blocks; seeded shallow NAF weights; zero sensor adapter and RGB residual head"
            if a.family == "nafx"
            else "strict RGB donor; zero sensor adapter and RGB residual head"
        ),
        "curriculum": "native patches 192, 256, 320 at 0%, 40%, 80%; camera banks at native size",
        "learning_rate": [1e-4, 5e-6],
        "warmup": warmup,
        "objective": "stage-one-v1",
    }
    if a.warm_start:
        recipe.update(
            run_name=name,
            initialization=headfit["method"],
            headfit_sha256=digest(cal),
            head_weight_sha256=digest(weights),
            naf_tail=a.naf_tail,
            shallow_blocks=a.shallow_blocks,
            learning_rate_groups={
                "peaks": {"trunk": 0.0001, "adapter": 0.0004, "rgb": 0.001},
                "warmup": {"trunk": warmup, "adapter": 75, "rgb": 25},
                "multiplier_decay_updates": 4000,
            },
        )
    recipe_file = out / "recipe.json"
    if recipe_file.exists() and json.loads(recipe_file.read_text()) != recipe:
        raise ValueError("Existing run uses a different training recipe")
    atomic(recipe_file, lambda p: p.write_text(json.dumps(recipe, indent=2) + "\n"))
    resume = out / "resume.pt"
    step, previous_seconds = 0, 0.0
    if resume.exists():
        s = torch.load(resume, map_location="cpu", weights_only=True)
        if s["recipe"] != recipe:
            raise ValueError("Resume binding differs")
        model.load_state_dict(s["raw"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["optimizer"])
        step, previous_seconds = s["step"], s["active_seconds"]
        del s
    if step > until:
        raise ValueError("Requested an older boundary than the saved optimizer")
    boundary = min(until, step + a.slice_steps) if a.slice_steps else until
    kernels = kernel_policy(a.family)
    if kernels["compiled"]:
        compile_blocks(
            model,
            strict_casts=kernels["strict_casts"],
            gated_only=kernels["gated_only"],
            ffn_only=kernels["ffn_only"],
        )
    implementation = freeze_sources()
    recover_log(out / "updates.jsonl", step)
    photo_forward, forward_proof = a.micro, None
    timing = Path("docs/results/v11-backbone-gate0") / f"{name}-forward-batch-192.json"
    if timing.exists() and a.micro == 4 and a.batch % 8 == 0:
        record = json.loads(timing.read_text())
        if (
            record["use_eight"]
            and record["recipe_sha256"] == digest(recipe_file)
            and record["trainer_sha256"] == digest(__file__)
            and record["torch"] == str(torch.__version__)
            and record["device"] == torch.cuda.get_device_name()
            and record["kernel_policy"] == kernels
        ):
            photo_forward, forward_proof = 8, digest(timing)
    with (out / "segments.jsonl").open("a") as segments:
        segments.write(
            json.dumps(
                {
                    "from": step,
                    "until": boundary,
                    "implementation": implementation,
                    "training_kernels": kernels,
                    "photo192_forward_batch": photo_forward,
                    "forward_batch_evidence": forward_proof,
                    "torch": str(torch.__version__),
                    "gpu": torch.cuda.get_device_name(),
                }
            )
            + "\n"
        )
    model.train()
    start = monotonic()
    training_parameters = list(model.parameters())
    ema_parameters = list(ema.parameters())
    stop = False

    def interrupt(sig, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def elapsed():
        return previous_seconds + monotonic() - start

    def save(snapshot):
        torch.cuda.synchronize()
        atomic(
            resume,
            lambda p: torch.save(
                {
                    "recipe": recipe,
                    "step": step,
                    "active_seconds": elapsed(),
                    "raw": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                p,
            ),
        )
        if snapshot:
            ck = out / f"{name}-{step:06d}.safetensors"
            meta = dict(
                architecture="NativeSensorBackbone",
                backbone=a.family,
                donor=DONORS[a.family],
                weights="EMA",
                step=str(step),
                recipe=digest(recipe_file),
                **calibration,
            )
            if a.warm_start:
                meta.update(native_naf_tail=a.naf_tail, native_shallow_blocks=str(a.shallow_blocks))
            weights = {k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}
            atomic(ck, lambda p: save_file(weights, p, metadata=meta))
            receipt = {
                "checkpoint": ck.name,
                "sha256": digest(ck),
                "step": step,
                "examples": step * a.batch,
                "active_seconds": elapsed(),
                "recipe": digest(recipe_file),
                "complete": step == a.steps,
                "implementation": implementation,
            }
            atomic(
                ck.with_suffix(".json"),
                lambda p: p.write_text(json.dumps(receipt, indent=2) + "\n"),
            )
        atomic(
            out / "progress.json",
            lambda p: p.write_text(json.dumps({"step": step, "active_seconds": elapsed()}) + "\n"),
        )
        print("saved", step, flush=True)

    if step == until and not (out / f"{name}-{step:06d}.json").exists():
        # A SIGKILL can land between publishing the optimizer and its export.
        save(True)
    with (out / "updates.jsonl").open("a", buffering=1) as log:
        while step < boundary and not stop:
            step += 1
            p = step / a.steps
            size = 192 if p <= 0.4 else (256 if p <= 0.8 else 320)
            phase = max(0.0, (step - warmup) / max(1, a.steps - warmup))
            cosine_lr = 5e-6 + 0.5 * (1e-4 - 5e-6) * (1 + math.cos(math.pi * phase))
            lr = min(1.0, step / warmup) * cosine_lr
            for group in opt.param_groups:
                group["lr"] = (
                    group_lr(group["group_name"], step, cosine_lr, warmup) if a.warm_start else lr
                )
            opt.zero_grad(set_to_none=True)
            losses = []
            domain = DOMAINS[(step - 1) % len(DOMAINS)]
            group = photo_forward if domain == "photo" and size == 192 else a.micro
            for start_index in range(0, a.batch, group):
                batches = [
                    src.batch(step, offset, a.micro, size, a.batch)
                    for offset in range(start_index, start_index + group, a.micro)
                ]
                _, terms = forward_losses(model, batches)
                loss = terms[0] if len(terms) == 1 else torch.stack(terms).sum()
                (loss * (a.micro / a.batch)).backward()
                losses.extend(term.detach() for term in terms)
            b = batches[-1]
            norm = torch.nn.utils.clip_grad_norm_(
                training_parameters, 10.0, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                # Remove EMA startup bias after the freshly zeroed output head.
                decay = min(0.9995, (1 + step) / (10 + step))
                torch._foreach_lerp_(ema_parameters, training_parameters, 1 - decay)
            gnorm = norm.item()
            record = {
                "step": step,
                "examples": step * a.batch,
                "active_seconds": elapsed(),
                "domain": b["domain"],
                "patch": list(b["target"].shape[-2:]),
                "loss": torch.stack(losses).mean().item(),
                "lr": lr,
                "grad_norm": gnorm,
                "clip": min(1.0, 10.0 / max(gnorm, 1e-20)),
                "max_gb": torch.cuda.max_memory_allocated() / 1e9,
                "forward_batch": group,
            }
            if a.warm_start:
                record["group_lr"] = {g["group_name"]: g["lr"] for g in opt.param_groups}
            log.write(json.dumps(record) + "\n")
            if step <= 3 or step % 25 == 0:
                print(record, flush=True)
            snapshot = step % a.snapshot_every == 0 or step == until
            if step % a.save_every == 0 or snapshot or stop or step == boundary:
                save(snapshot)
    print("training endpoint" if step == a.steps else "resumable segment", step, flush=True)


if __name__ == "__main__":
    main()
