"""Train the wider field student on local crops and co-registered noisy scene context."""

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from train_packed_unfolded import digest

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


def restore_inputs(batch):
    return [batch[k] for k in ("packed", "variance", "colors", "wb", "matrix")]


def main(config):
    cfg = json.loads(config.read_text())
    recipe = json.loads(Path(cfg["base_recipe"]).read_text())
    dark_shape = configured_dark_shape(cfg.get("dark_calibration"))
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    parent, state = load_checkpoint(cfg["parent"], "cpu")
    if (
        state["loaded_sha256"] != cfg["parent_sha256"]
        or digest(recipe["manifest"]) != recipe["manifest_sha256"]
    ):
        raise ValueError("Parent or train corpus mismatch")
    del state
    teacher, state = load_checkpoint(recipe["teacher"], "cuda")
    if state["loaded_sha256"] != recipe["teacher_sha256"]:
        raise ValueError("Teacher hash mismatch")
    del state
    teacher.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    mc = ModelConfig.from_checkpoint(parent.config.to_dict())
    mc.unfolded_multiscale = True
    mc.dino = True
    mc.dino_model, mc.dino_revision = teacher.config.dino_model, teacher.config.dino_revision
    model = JointDemosaic(mc)
    missing, extra = model.load_state_dict(parent.state_dict(), strict=False)
    if extra or any(not k.startswith(("unfolded.multiscale.", "context.")) for k in missing):
        raise ValueError("Inherited packed weights do not match")
    del parent
    model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    averaged = [ema.get_parameter(k) for k in trainable]
    opt = torch.optim.AdamW(trainable.values(), lr=cfg["learning_rate"], fused=True)
    rows = [json.loads(line) for line in Path(recipe["manifest"]).read_text().splitlines()]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Multiscale training requires the isolated train split")
    out = Path(cfg["run"])
    out.mkdir(exist_ok=True, parents=True)
    latest = out / "last.pt"
    start = elapsed = 0
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["recipe"] != cfg:
            raise ValueError("Different continuation recipe")
        for net, key in ((model, "model"), (ema, "ema")):
            missing, extra = net.load_state_dict(saved[key], strict=False)
            if extra or any(not k.startswith("context.backbone.") for k in missing):
                raise ValueError("Incomplete trainable state")
        opt.load_state_dict(saved["optimizer"])
        start, elapsed = saved["step"], saved["seconds"]
    began = time.monotonic()
    b = cfg["batch"]
    total = sum(n for _, n in cfg["curriculum"])
    prev = 0
    pool = ThreadPoolExecutor(max_workers=b)
    for size, n in cfg["curriculum"]:
        end = prev + n
        if start >= end:
            prev = end
            continue
        eligible = [r for r in rows if min(r["shape"][:2]) >= 2 * size]
        common = {
            "manifest": recipe["manifest"],
            "records": eligible,
            "seed": cfg["seed"],
            "native_crop": True,
        }
        tile = CleanDataset(
            **common,
            patch_size=size,
            augmentation_downsample=2,
            synthetic_fraction=0.15,
            weak_texture_fraction=0.10,
            mesh_texture_fraction=0.05,
            flat_fraction=0.08,
            flat_chroma_stops=6,
        )
        surrounding = CleanDataset(**common, patch_size=size * 2, synthetic_fraction=0.0)
        real = PairedDataset(recipe["paired_manifest"], patch_size=size, seed=cfg["seed"])

        def read(step, real=real, surrounding=surrounding, tile=tile):
            if step % cfg["paired_every"] == 0:
                src = real
            else:
                src = surrounding if step % 3 == 1 else tile
            return [pool.submit(src.__getitem__, i) for i in range(step * b, (step + 1) * b)]

        first = max(prev, start) + 1
        pending = read(first)
        for step in range(first, end + 1):
            entries = [item.result() for item in pending]
            if step < end:
                pending = read(step + 1)
            torch.manual_seed(cfg["seed"] + step)
            paired = step % cfg["paired_every"] == 0
            if paired:
                obs = {k: v.cuda() for k, v in torch.utils.data.default_collate(entries).items()}
            else:
                rgb = torch.stack([item["rgb"] for item in entries]).cuda()
                if step % 5 == 1:
                    luma = (
                        rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
                    ).sum(1, keepdim=True)
                    rgb = luma + 1.35 * (rgb - luma)
                if step % 7 == 1:
                    rgb = chromatic_aberration(rgb, 1.25)
                obs = degrade(
                    rgb,
                    broad_camera=True,
                    preserve_negative_read_noise=True,
                    reconstruct_highlights=True,
                    noise_free_fraction=0.1,
                    retain_sensor_target=True,
                    retain_noise_settings=True,
                )
                if step % 5 == 2:
                    sensor_stress(obs, dark_shape)
            raw, _, colors, wb, mat = restore_inputs(obs)
            preview = scene_preview(raw, colors, wb, mat, 224)
            if raw.shape[-1] > size // 2:
                # Offsets are Bayer aligned, and the guide only sees the actual noisy exposure.
                x, y = torch.randint((2 * size - size) // 2 + 1, (2,), device="cpu").tolist()
                for k in ("packed", "variance"):
                    obs[k] = obs[k][..., y : y + size // 2, x : x + size // 2]
                for k in ("target", "sensor_target"):
                    obs[k] = obs[k][..., 2 * y : 2 * y + size, 2 * x : 2 * x + size]
            model.set_noise(obs["shot"], obs["read"])
            with torch.autocast("cuda", torch.bfloat16):
                guide = model.packed_scene_embedding(preview)
                pred = model(*restore_inputs(obs), scene_embedding=guide)
            if paired:
                loss = paired_reconstruction_loss(pred, obs)[0]
            else:
                loss = fidelity_loss(pred, obs)
                if step % cfg["teacher_every"] == 1:
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        teacher.set_noise(obs["shot"], obs["read"])
                        distilled = teacher(*restore_inputs(obs))
                    loss = (
                        loss
                        + 0.55 * (render(pred, wb, mat) - render(distilled, wb, mat)).abs().mean()
                    )
            opt.param_groups[0]["lr"] = (
                cfg["learning_rate"]
                * min(step / 75, 1)
                * (0.1 + 0.9 * (1 + math.cos(math.pi * step / total)) / 2)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(averaged, list(trainable.values()), max(0.01, 1 / step))
            if step % 100 == 0 or step == 1:
                print(step, size, float(loss.detach()), round(time.monotonic() - began), flush=True)
            if step % 500 == 0 or step == end:

                def weights(net):
                    return {
                        k: v
                        for k, v in net.state_dict().items()
                        if not k.startswith("context.backbone.")
                    }

                tmp = out / "saving.pt"
                torch.save(
                    {
                        "model": weights(model),
                        "ema": weights(ema),
                        "model_config": mc.to_dict(),
                        "optimizer": opt.state_dict(),
                        "recipe": cfg,
                        "step": step,
                        "seconds": elapsed + time.monotonic() - began,
                    },
                    tmp,
                )
                tmp.replace(latest)
        prev = end
    pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    main(p.parse_args().config)
