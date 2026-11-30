"""Continue a trained packed student with hidden E4M3 QAT and six oriented wavelets."""

import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from modelopt.torch import quantization as mtq
from pytorch_wavelets import DTCWTForward
from train_packed_unfolded import digest

from demosaic.color import render
from demosaic.data import CleanDataset, degrade
from demosaic.inference import load_checkpoint
from demosaic.model import JointDemosaic
from demosaic.paired_training import PairedDataset, paired_reconstruction_loss
from demosaic.unfolded_training import configured_dark_shape, fidelity_loss, sensor_stress


def main(config):
    cfg = json.loads(Path(config).read_text())
    recipe = json.loads(Path(cfg["corpus_recipe"]).read_text())
    device = "cuda"
    dark_shape = configured_dark_shape(cfg.get("dark_calibration"))
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    model, state = load_checkpoint(cfg["parent"], device)
    model.to(memory_format=torch.channels_last)
    if (
        state["loaded_sha256"] != cfg["parent_sha256"]
        or digest(recipe["manifest"]) != recipe["manifest_sha256"]
    ):
        raise ValueError("Checkpoint or corpus mismatch")
    del state
    out = Path(cfg["run"])
    out.mkdir(exist_ok=True, parents=True)
    rows = [json.loads(line) for line in Path(recipe["manifest"]).read_text().splitlines()]
    if any(row["split"] != "train" for row in rows):
        raise ValueError("QAT requires a train-only corpus")
    clean = CleanDataset(
        recipe["manifest"],
        patch_size=256,
        records=[r for r in rows if min(r["shape"][:2]) >= 512],
        augmentation_downsample=2,
        synthetic_fraction=0.12,
        weak_texture_fraction=0.07,
        mesh_texture_fraction=0.04,
        flat_fraction=0.07,
        flat_chroma_stops=6,
        seed=cfg["seed"],
    )
    paired = PairedDataset(recipe["paired_manifest"], patch_size=256, seed=cfg["seed"])
    b = cfg["batch"]
    pool = ThreadPoolExecutor(max_workers=b)

    def read(i):
        return [pool.submit(clean.__getitem__, i * b + k) for k in range(b)]

    def inputs(batch):
        return [batch[k] for k in ("packed", "variance", "colors", "wb", "matrix")]

    def observe(entries, i):
        rgb = torch.stack([e.result()["rgb"] for e in entries]).cuda()
        # Saturation extrapolation in linear working coordinates, before sensor response.
        if i % 6 == 1:
            luma = (rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(
                1, keepdim=True
            )
            rgb = luma + 1.45 * (rgb - luma)
        obs = degrade(
            rgb,
            broad_camera=True,
            preserve_negative_read_noise=True,
            reconstruct_highlights=True,
            noise_free_fraction=0.12,
            retain_sensor_target=True,
            retain_noise_settings=True,
        )
        if i % 5 == 1:
            sensor_stress(obs, dark_shape)
        return obs

    began = time.monotonic()
    names = [f"unfolded.stages.{s}.{key}" for s in range(2) for key in ("reduce", "expand")]
    qc = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            *[
                {
                    "quantizer_name": n + "." + part + "_quantizer",
                    "cfg": {"num_bits": (4, 3), "axis": None},
                    "enable": True,
                }
                for n in names
                for part in ("input", "weight")
            ],
        ],
        "algorithm": "max",
    }

    def calibrate(m):
        for i in range(24):
            batch = observe(read(i), i)
            m.set_noise(batch["shot"], batch["read"])
            m(*inputs(batch))

    mtq.quantize(model, qc, forward_loop=calibrate)
    modules = dict(model.named_modules())
    scales = {
        n: {k: float(getattr(modules[n], k + "_quantizer").amax) for k in ("weight", "input")}
        for n in names
    }
    original = copy.deepcopy(model.config)
    original.unfolded_fp8 = True
    replay = JointDemosaic(original).cuda().to(memory_format=torch.channels_last)
    for n in names:
        block = replay.get_submodule(n)
        for k, v in scales[n].items():
            getattr(block, k + "_amax").fill_(v)

    # For the deployment checkpoint retain the same FP32 weights and static ModelOpt calibration.
    def copy_weights():
        with torch.no_grad():
            source = dict(model.named_parameters())
            for k, p in replay.named_parameters():
                p.copy_(source[k])

    copy_weights()
    test = observe(read(24), 24)
    model.set_noise(test["shot"], test["read"])
    replay.set_noise(test["shot"], test["read"])
    with torch.no_grad():
        a, both = model(*inputs(test)), replay(*inputs(test))
        mismatch = float((a - both).abs().max())
        if mismatch > 1e-4:
            from demosaic.unfolded import scaled_e4m3

            print(
                [
                    (n, type(q).__name__)
                    for n, q in model.named_modules()
                    if getattr(q, "is_enabled", False) is True
                ],
                flush=True,
            )
            for n in names:
                q = modules[n].input_quantizer
                test_tensor = torch.randn(1, 12, 16, 16, device="cuda")
                print(
                    n,
                    q,
                    scales[n],
                    float((q(test_tensor) - scaled_e4m3(test_tensor, q.amax)).abs().max()),
                    flush=True,
                )
    if mismatch > 1e-4:
        raise ValueError(f"Portable FP8 replay differs from ModelOpt: {mismatch}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], fused=True)
    ema = copy.deepcopy(replay).requires_grad_(False)
    wavelets = DTCWTForward(J=1).cuda()
    first = 0
    elapsed = 0
    latest = out / "resume.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["recipe"] != cfg:
            raise ValueError("QAT resume recipe mismatch")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        first, elapsed = saved["step"], saved["seconds"]
    pending = read(100 + first)
    for i in range(first + 1, cfg["steps"] + 1):
        torch.manual_seed(cfg["seed"] + i)
        entries, pending = pending, read(100 + i)
        if i % 10 == 0:
            for e in entries:
                e.result()
            obs = {
                k: v.cuda()
                for k, v in torch.utils.data.default_collate(
                    [paired[i * b + k] for k in range(b)]
                ).items()
            }
        else:
            obs = observe(entries, i)
        model.set_noise(obs["shot"], obs["read"])
        with torch.autocast("cuda", torch.bfloat16):
            pred = model(*inputs(obs))
        if i % 10 == 0:
            loss = paired_reconstruction_loss(pred, obs)[0]
        else:
            loss = fidelity_loss(pred, obs)
            if i % 2:
                diff = render(pred, obs["wb"], obs["matrix"]) - render(
                    obs["target"], obs["wb"], obs["matrix"]
                )
                _, bands = wavelets(diff)
                loss = loss + 0.10 * bands[0].abs().mean()
        opt.param_groups[0]["lr"] = cfg["learning_rate"] * (
            0.15 + 0.85 * (1 + math.cos(math.pi * i / cfg["steps"])) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            weights = dict(model.named_parameters())
            torch._foreach_lerp_(
                list(ema.parameters()), [weights[k] for k, _ in ema.named_parameters()], 0.015
            )
        if i % 100 == 0:
            print(i, round(float(loss.detach()), 5), round(time.monotonic() - began), flush=True)
        if i % 500 == 0 or i == cfg["steps"]:
            copy_weights()
            duration = elapsed + time.monotonic() - began
            temp = out / "saving.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "recipe": cfg,
                    "step": i,
                    "seconds": duration,
                },
                temp,
            )
            temp.replace(latest)
            torch.save(
                {
                    "model": replay.state_dict(),
                    "ema": ema.state_dict(),
                    "model_config": original.to_dict(),
                    "step": i,
                    "seconds": duration,
                    "recipe": cfg,
                    "scales": scales,
                    "replay_max_abs": mismatch,
                },
                temp,
            )
            temp.replace(out / "last.pt")
    pool.shutdown()


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
