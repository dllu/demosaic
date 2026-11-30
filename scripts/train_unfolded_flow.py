"""Fit a deterministic raw-conditioned transport on independent train-only paired paths."""

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from train_packed_unfolded import digest

from demosaic.data import CleanDataset, degrade
from demosaic.inference import load_checkpoint
from demosaic.unfolded import scene_preview
from demosaic.unfolded_flow import DetailFlow


def main(parent, parent_sha, out, steps):
    recipe = json.loads(Path("configs/packed-unfolded-research.json").read_text())
    seed = 90271
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    base, state = load_checkpoint(parent, "cuda")
    if (
        state["loaded_sha256"] != parent_sha
        or digest(recipe["manifest"]) != recipe["manifest_sha256"]
    ):
        raise ValueError("Parent or training split mismatch")
    del state
    base.eval().requires_grad_(False)
    rows = [json.loads(r) for r in Path(recipe["manifest"]).read_text().splitlines()]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Expected only train photos")
    data = CleanDataset(
        recipe["manifest"],
        records=[r for r in rows if min(r["shape"][:2]) >= 512],
        patch_size=256,
        augmentation_downsample=2,
        seed=seed,
        synthetic_fraction=0.22,
        weak_texture_fraction=0.16,
        mesh_texture_fraction=0.08,
        flat_fraction=0.12,
        flat_chroma_stops=6,
    )
    model = DetailFlow().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, fused=True)
    out.mkdir(exist_ok=True, parents=True)
    file = out / "flow.pt"
    first = elapsed = 0
    if file.exists():
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if saved["parent_sha256"] != parent_sha or saved["horizon"] != steps:
            raise ValueError("Cannot resume different flow recipe")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        first, elapsed = saved["step"], saved["seconds"]
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:

        def read(step):
            return [pool.submit(data.__getitem__, i) for i in range(4 * step, 4 * step + 4)]

        pending = read(first)
        for step in range(first + 1, steps + 1):
            torch.manual_seed(seed + step)
            rgb = torch.stack([j.result()["rgb"] for j in pending]).cuda()
            pending = read(step)
            obs = degrade(
                rgb,
                broad_camera=True,
                noise_free_fraction=0.08,
                preserve_negative_read_noise=True,
                reconstruct_highlights=True,
            )
            raw, var, colors, wb, mat = [
                obs[k] for k in ("packed", "variance", "colors", "wb", "matrix")
            ]
            base.set_noise(obs["shot"], obs["read"])
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                guide = base.unfolded.encoder(scene_preview(raw, colors, wb, mat))
                x0 = base(raw, var, colors, wb, mat, scene_embedding=guide)
            t = torch.rand(len(raw), 1, 1, 1, device="cuda")
            target = obs["target"]
            state = torch.lerp(x0, target, t)
            with torch.autocast("cuda", torch.bfloat16):
                v = model.velocity(state, x0, raw, var, colors, t, guide)
            # Conditional squared velocity error, normalized only by observed noise and brightness.
            scale = 0.012 + torch.nn.functional.interpolate(
                (var.mean(1, keepdim=True).sqrt() + 0.08 * raw.mean(1, keepdim=True).clamp(0, 1)),
                scale_factor=2,
            )
            loss = ((v - (target - x0)) / scale).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), max(0.02, 1 / step)
                )
            if step % 100 == 0:
                print(step, float(loss.detach()), round(time.monotonic() - began), flush=True)
            if step % 250 == 0 or step == steps:
                temp = out / "saving.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": step,
                        "horizon": steps,
                        "seconds": elapsed + time.monotonic() - began,
                        "parent_sha256": parent_sha,
                        "parent": str(parent),
                        "width": 24,
                        "batch": 4,
                        "seed": seed,
                        "training_manifest_sha256": recipe["manifest_sha256"],
                    },
                    temp,
                )
                temp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("parent_sha")
    p.add_argument("output", type=Path)
    p.add_argument("--steps", default=1800, type=int)
    a = p.parse_args()
    main(a.parent, a.parent_sha, a.output, a.steps)
