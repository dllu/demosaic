"""Progressive packed-Bayer distillation. Resume from the last completed update."""

import argparse
import copy
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from demosaic.color import render
from demosaic.data import CleanDataset, degrade
from demosaic.inference import load_checkpoint
from demosaic.model import JointDemosaic, ModelConfig
from demosaic.paired_training import PairedDataset, paired_reconstruction_loss
from demosaic.unfolded import scene_preview
from demosaic.unfolded_training import (
    chromatic_aberration,
    configured_dark_shape,
    fidelity_loss,
    sensor_stress,
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(path):
    recipe = json.loads(path.read_text())
    run = Path(recipe["run"])
    run.mkdir(parents=True, exist_ok=True)
    seed, batch_size = recipe["seed"], recipe["batch"]
    dark_shape = configured_dark_shape(recipe.get("dark_calibration"))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    manifest = Path(recipe["manifest"])
    if digest(manifest) != recipe["manifest_sha256"]:
        raise ValueError("Training corpus hash mismatch")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Expected a train-only Commons manifest")
    config = ModelConfig(
        restoration_backbone="packed-unfolded",
        width=recipe["width"],
        physical_anchors=True,
        variance_stabilization=True,
    )
    model = JointDemosaic(config).cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    teacher, state = load_checkpoint(recipe["teacher"], "cuda")
    if state["loaded_sha256"] != recipe["teacher_sha256"]:
        raise ValueError("Distillation checkpoint hash mismatch")
    del state
    teacher.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], fused=True)
    first = elapsed = 0
    last = run / "last.pt"
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location="cpu")
        if saved["recipe"] != recipe:
            raise ValueError("Cannot resume a different recipe")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        first, elapsed = saved["step"], saved["seconds"]
    began = time.monotonic()
    curriculum, start = recipe["curriculum"], 0
    total = sum(n for _, n in curriculum)
    for size, count in curriculum:
        end = start + count
        if end <= first:
            start = end
            continue
        eligible = [r for r in rows if min(r["shape"][:2]) >= 2 * size]
        clean = CleanDataset(
            manifest,
            records=eligible,
            patch_size=size,
            synthetic_fraction=0.12,
            flat_fraction=0.06,
            weak_texture_fraction=0.08,
            mesh_texture_fraction=0.04,
            augmentation_downsample=2,
            flat_chroma_stops=5,
            seed=seed,
            native_crop=True,
        )
        paired = (
            PairedDataset(recipe["paired_manifest"], patch_size=size, seed=seed) if start else None
        )
        step = max(start, first)
        pool = ThreadPoolExecutor(max_workers=batch_size)

        def next_batch(index, clean=clean, pool=pool):
            return [
                pool.submit(clean.__getitem__, i)
                for i in range(index * batch_size, (index + 1) * batch_size)
            ]

        pending = next_batch(step)
        for _ in range(step, end):
            entry = torch.utils.data.default_collate([item.result() for item in pending])
            if step + 1 < end:
                pending = next_batch(step + 1)
            step += 1
            torch.manual_seed(seed + step)
            fraction = step / total
            opt.param_groups[0]["lr"] = (
                recipe["learning_rate"]
                * min(step / 40, 1)
                * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)
            )
            real = paired is not None and step % recipe["paired_every"] == 0
            if real:
                obs = torch.utils.data.default_collate(
                    [paired[i] for i in range((step - 1) * batch_size, step * batch_size)]
                )
                obs = {k: v.cuda() for k, v in obs.items()}
            else:
                rgb = entry["rgb"].cuda(non_blocking=True)
                if step % 6 == 0:
                    rgb = chromatic_aberration(rgb, 1.25)
                obs = degrade(
                    rgb,
                    broad_camera=True,
                    preserve_negative_read_noise=True,
                    reconstruct_highlights=True,
                    noise_free_fraction=0.08,
                    retain_sensor_target=True,
                    retain_noise_settings=True,
                )
                if step % 5 == 1:
                    sensor_stress(obs, dark_shape)
            inp = [obs[k] for k in ("packed", "variance", "colors", "wb", "matrix")]
            model.set_noise(obs["shot"], obs["read"])
            with torch.autocast("cuda", torch.bfloat16):
                preview = scene_preview(inp[0], inp[2], inp[3], inp[4])
                emb = model.unfolded.encoder(preview)
                prediction = model(*inp, scene_embedding=emb)
            loss = (
                paired_reconstruction_loss(prediction, obs)[0]
                if real
                else fidelity_loss(prediction, obs)
            )
            if not start and step % recipe["teacher_every"] == 0:
                # One member per batch supplies native teacher RGB and a frozen global semantic target.
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    teacher.set_noise(obs["shot"][:1], obs["read"][:1])
                    distilled = teacher(*[x[:1] for x in inp])
                    pixels = (preview[:1] - teacher.context.mean) / teacher.context.std
                    semantic = teacher.context.backbone(
                        pixels, output_hidden_states=True
                    ).hidden_states[-1]
                    semantic = F.adaptive_avg_pool1d(
                        semantic.float().mean((-2, -1))[:, None], 32
                    ).flatten(1)
                loss = (
                    loss
                    + 0.4
                    * (
                        render(prediction[:1], inp[3][:1], inp[4][:1])
                        - render(distilled, inp[3][:1], inp[4][:1])
                    )
                    .abs()
                    .mean()
                )
                loss = (
                    loss
                    + 0.003 * (1 - F.cosine_similarity(emb[:1].float().flatten(1), semantic)).mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(model.parameters()),
                    max(1 - recipe["ema"], 1 / step),
                )
            if step % 25 == 0 or step == 1:
                print(
                    step,
                    size,
                    float(loss.detach()),
                    round(elapsed + time.monotonic() - began, 2),
                    flush=True,
                )
            if step % 100 == 0 or step == end:
                torch.cuda.synchronize()
                state = {
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "model_config": config.to_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "seconds": elapsed + time.monotonic() - began,
                    "recipe": recipe,
                    "paired_sha256": digest(recipe["paired_manifest"]),
                }
                tmp = run / "saving.pt"
                torch.save(state, tmp)
                tmp.replace(last)
        pool.shutdown()
        start = end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    main(parser.parse_args().config)
