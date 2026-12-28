"""Train one source-bound NAFNet continuation on the GB10, under the native GPU lock."""

import argparse
import copy
import fcntl
import json
import signal
from pathlib import Path
from time import monotonic

import torch
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from nafnet_continuation_data import (
    CONFIG,
    ContinuationBatches,
    frozen_photos,
    parent_endpoint,
    read,
    schedule,
)
from paired_optical_training import calibrated_psf_response, optical_profile_risk
from safetensors.torch import load_file, save_file
from sensor_tail_training import SensorTailCalibration
from torch.nn import functional as F
from train_native_backbone import (
    atomic,
    compile_blocks,
    freeze_sources,
    kernel_policy,
    objective,
    recover_log,
)

from demosaic.native_optical import OpticalNAFNet
from demosaic.unified_backbone import NativeSensorBackbone
from demosaic.unified_gat import signed_gat


def predict(model, b, optics, *, return_stages=False):
    model.set_noise(b["shot"], b["read"])
    kwargs = (
        {"lens_offsets": b["field"], "prior_present": b["available"], "blur_sigma": b["sigma"]}
        if optics
        else {}
    )
    if return_stages:
        kwargs["return_stages"] = True
    with torch.autocast(
        b["raw"].device.type,
        dtype=torch.bfloat16,
        enabled=b["raw"].is_cuda and not b.get("benchmark_fp32", False),
    ):
        z = model(
            b["raw"],
            None,
            b["colors"],
            b["wb"],
            b["matrix"],
            return_gat=True,
            saturation_cutoff=b["saturation_cutoff"],
            **kwargs,
        )
    return z


def loss(model, b, optics, *, extra=None, preclamp=False, paired_weight=0.20):
    stages = None
    if optics and preclamp:
        z, stages = predict(model, b, optics, return_stages=True)
    else:
        z = predict(model, b, optics)
    value = objective(z, b, paired_weight=paired_weight)
    if extra is not None:
        value = value + (extra(z, b, stages) if stages is not None else extra(z, b))
    if optics:
        value = value + 0.03 * calibrated_psf_response(z, b) + 0.015 * optical_profile_risk(z, b)
    elif b["domain"] == "flat":
        # Penalize spatially coherent residuals on exact constant and sloping targets.
        err = (z - signed_gat(b["target"], b["shot"], b["read"]))[..., 8:-8, 8:-8]
        pooled = F.avg_pool2d(err, 16, 8)
        band = pooled - pooled.mean((-2, -1), keepdim=True)
        value = value + 0.03 * torch.log1p(band.square().mean((1, 2, 3)) / 0.001**2).mean()
    return value


def train(stage, until):
    cfg = read(CONFIG)
    optics = stage == "stage2"
    plan = cfg[stage]
    total = plan["steps"]
    until = total if until is None else until
    parent = ROOT / (cfg["stage1b"]["run_name"] if optics else cfg["parent"])
    parent_step = cfg["stage1b"]["steps"] if optics else cfg["parent_step"]
    ck, parent_sha, parent_recipe, meta = parent_endpoint(
        parent, parent_step, None if optics else cfg["parent_recipe_sha256"]
    )
    photos, release = frozen_photos(Path(cfg["corpus"]), cfg["release"], plan["seed"])
    if optics and parent_recipe["corpus"] != release:
        raise ValueError("Stage 2 requires the same frozen release as Stage 1B")
    torch.set_num_threads(3)
    torch.manual_seed(plan["seed"])
    torch.backends.cudnn.benchmark = False
    decision_file = ROOT / "continuation/cab-tail-decision.json"
    decision = read(decision_file)
    origin = parent_recipe["parent_ema_sha256"] if optics else parent_sha
    if decision["parent_ema_sha256"] != origin or type(decision["enabled"]) is not bool:
        raise ValueError("Tail decision refers to a different 80k endpoint")
    calibration_path = Path(cfg["tail_calibration"])
    fit = read(calibration_path)
    if (
        digest(calibration_path) != cfg["tail_calibration_sha256"]
        or fit["training_index"] != parent_recipe["sources"]["paired"]
    ):
        raise ValueError("Read-noise tail fit differs from the independent training bank")
    tails = SensorTailCalibration(fit, "cuda") if decision["enabled"] else None
    src = ContinuationBatches(photos, parent_recipe["sources"], tails)
    out = ROOT / plan["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    model = OpticalNAFNet() if optics else NativeSensorBackbone("nafnet")
    weights = load_file(ck)
    if optics:
        # Strictly check every inherited tensor; only the newly initialized head can be absent.
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if (
            set(missing) != {"optical_head." + k for k in model.optical_head.state_dict()}
            or unexpected
        ):
            raise ValueError("Optical warm start differs from the complete Stage-1B trunk")
        model.requires_grad_(False)
        model.optical_head.requires_grad_(True)
    else:
        model.load_state_dict(weights, strict=True)
    del weights
    calibration = {k: meta[k] for k in ("sensor_radiometry", "electron_anchors")}
    # Import the lazy optical simulator before recording its source archive.
    if optics:
        import diffraction_training  # noqa: F401
    impl = freeze_sources()
    recipe = {
        **plan,
        "stage": stage,
        "family": "nafnet",
        "donor": meta["donor"],
        "calibration": calibration,
        "parent_ema_sha256": parent_sha,
        "parent_run": parent.name,
        "parent_step": parent_step,
        "parent_recipe_sha256": meta["recipe"],
        "sources": src.sources,
        "cab_tail_decision": decision,
        "cab_tail_decision_sha256": digest(decision_file),
        "tail_calibration_sha256": cfg["tail_calibration_sha256"],
        "corpus": release,
        "learning_rate": "linear warmup, stable, cosine decay",
        "objective": "paired optical response and profile risk"
        if optics
        else "stage-one-v1 + pooled exact flat residual",
        "trainable": "optical head" if optics else "full network",
        "ema_decay": 0.9995,
        "optimizer": "fresh AdamW (0.9,0.99), weight decay 0.0001, clip norm 10",
        "training_source_manifest": impl["manifest"],
        "source_commit": Path("REVISION").read_text().strip(),
    }
    if optics:
        meta["native_optical_readout"] = "local-derivatives-v1"

    def make_batch(step, offset, micro, size, batch):
        if optics:
            return src.optics(step, offset, micro, size, batch)
        return src.batch(step + parent_step, offset, micro, size, batch)

    optimize(model, recipe, meta, impl, until, make_batch, lambda m, b: loss(m, b, optics))


def optimize(model, recipe, meta, impl, until, make_batch, compute_loss, *, pause_file=None):
    """Share the continuation optimizer, atomic recovery and EMA export protocol."""
    plan = recipe
    total = plan["steps"]
    out = ROOT / plan["run_name"]
    out.mkdir(exist_ok=True, parents=True)
    calibration = recipe["calibration"]
    parent_sha = recipe["parent_ema_sha256"]
    model.set_radiometry(json.loads(calibration["sensor_radiometry"]))
    model.set_electron_anchors(json.loads(calibration["electron_anchors"]))
    model = model.to(device="cuda", memory_format=torch.channels_last).train()
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    avg = [p for p, q in zip(ema.parameters(), model.parameters(), strict=True) if q.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=plan["lr_peak"], betas=(0.9, 0.99), weight_decay=1e-4, fused=True
    )
    recipe_path = out / "recipe.json"
    if recipe_path.exists() and read(recipe_path) != recipe:
        raise ValueError("Existing continuation recipe or training source differs")
    publish(recipe_path, recipe)
    recipe_sha = digest(recipe_path)
    resume = out / "resume.pt"
    step, seconds = 0, 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["recipe"] != recipe_sha:
            raise ValueError("Optimizer belongs to another continuation")
        model.load_state_dict(state["raw"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        step, seconds = state["step"], state["active_seconds"]
        del state
    if not 0 <= step <= until <= total:
        raise ValueError("Invalid continuation boundary")
    kernel = kernel_policy("nafnet")
    if kernel["compiled"]:
        compile_blocks(
            model,
            strict_casts=kernel["strict_casts"],
            gated_only=kernel["gated_only"],
            ffn_only=kernel["ffn_only"],
        )
    recover_log(out / "updates.jsonl", step)
    with (out / "segments.jsonl").open("a") as stream:
        print(
            json.dumps(
                {
                    "from": step,
                    "until": until,
                    "implementation": impl,
                    "training_kernels": kernel,
                    "gpu": torch.cuda.get_device_name(),
                    "torch": str(torch.__version__),
                }
            ),
            file=stream,
        )
    started = monotonic()
    batch, micro = plan["batch"], plan["micro"]
    stop = False

    def interrupt(sig, frame):
        nonlocal stop
        stop = True

    def save(export):
        active = seconds + monotonic() - started
        atomic(
            resume,
            lambda p: torch.save(
                {
                    "recipe": recipe_sha,
                    "step": step,
                    "active_seconds": active,
                    "raw": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                p,
            ),
        )
        if export:
            path = out / f"{out.name}-{step:06d}.safetensors"
            metadata = {
                **meta,
                "step": str(step),
                "recipe": recipe_sha,
                "parent_ema_sha256": parent_sha,
            }
            # The auxiliary predictor lives in resume.pt, never in the inference graph.
            weights = {
                k: v.detach().cpu().contiguous()
                for k, v in ema.state_dict().items()
                if not k.startswith("training_mosaic.")
            }
            atomic(path, lambda p: save_file(weights, p, metadata=metadata))
            publish(
                path.with_suffix(".json"),
                {
                    "checkpoint": path.name,
                    "sha256": digest(path),
                    "step": step,
                    "examples": step * batch,
                    "active_seconds": active,
                    "recipe": recipe_sha,
                    "complete": step == total,
                    "implementation": impl,
                },
            )
        publish(out / "progress.json", {"step": step, "active_seconds": active})
        print("saved", step, flush=True)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    if (
        step
        and (step == until or step % plan["snapshot_every"] == 0)
        and not (out / f"{out.name}-{step:06d}.json").exists()
    ):
        save(True)
    with (out / "updates.jsonl").open("a", buffering=1) as log:
        while step < until and not stop:
            step += 1
            size, lr = schedule(plan, step)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            losses = []
            for offset in range(0, batch, micro):
                b = make_batch(step, offset, micro, size, batch)
                value = compute_loss(model, b)
                (value * (micro / batch)).backward()
                losses.append(value.detach())
            norm = torch.nn.utils.clip_grad_norm_(params, 10, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    avg, params, 1 - min(plan["ema_decay"], (1 + step) / (10 + step))
                )
            row = {
                "step": step,
                "examples": step * batch,
                "domain": b["domain"],
                "patch": list(b["target"].shape[-2:]),
                "lr": lr,
                "grad_norm": norm.item(),
                "loss": torch.stack(losses).mean().item(),
                "active_seconds": seconds + monotonic() - started,
                "max_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            print(json.dumps(row, allow_nan=False), file=log)
            if step <= 3 or step % 100 == 0:
                print(row, flush=True)
            export = step % plan["snapshot_every"] == 0 or step == until
            paused = pause_file is not None and pause_file.exists() and step < until
            if export or stop or paused or step % plan["save_every"] == 0:
                save(export)
            if paused:
                raise SystemExit(75)  # Resume from this update after releasing the GPU lock.


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("stage1b", "stage2"))
    ap.add_argument("--until", type=int)
    args = ap.parse_args()
    with (ROOT / "training.lock").open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        train(args.stage, args.until)
