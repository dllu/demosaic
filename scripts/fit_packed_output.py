"""Fit the existing RGB output convolution on admitted training observations by ridge regression."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from naf_sensor_training import TrainingBank, draw
from safetensors import safe_open
from safetensors.torch import save_file
from unified_frame_training import calibrate_adc

from demosaic.unified_camera_stem import CameraStemGAT
from demosaic.unified_gat import signed_gat
from demosaic.unified_inference import load_unified
from demosaic.unified_packed_naf import PackedSensorNAF


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batches", type=int, default=160)
    p.add_argument("--photos", type=Path, default=Path(".cache/unified-gat-v1/bank2"))
    p.add_argument("--data", type=Path, default=Path(".cache/unified-v10/data"))
    a = p.parse_args()
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    digest = sha(a.checkpoint)
    model, _, _ = load_unified(a.checkpoint, digest)
    if isinstance(model, CameraStemGAT):
        layer_name = "backbone.m_tail"
    elif isinstance(model, PackedSensorNAF):
        layer_name = "output"
    else:
        raise ValueError("Expected a sensor model with an identifiable linear RGB head")
    layer = model.get_submodule(layer_name)
    bank = {k: TrainingBank(a.data / k) for k in ("native", "paired")}
    bank["photo"] = TrainingBank(a.photos, "bank.json")
    weights = layer.weight[:3]
    old = weights.float().flatten(1)
    if layer.bias is not None:
        old = torch.cat((old, layer.bias[:3, None].float()), 1)
    d = old.shape[1]
    gram = old.new_zeros(3, d, d, dtype=torch.float64)
    rhs = old.new_zeros(3, d, 1, dtype=torch.float64)
    tapped = []
    hook = layer.register_forward_pre_hook(lambda module, args: tapped.append(args[0]))
    t = time.perf_counter()
    domains = {}
    with torch.inference_mode():
        for k in range(a.batches):
            seed = 316729 + k
            rng = np.random.default_rng(seed)
            i = int(rng.integers(0, 20000)) * 20 + k % 20
            gen = torch.Generator(device="cuda").manual_seed(seed)
            b = draw(bank, i, 4, 256, gen, rng)
            calibrate_adc(b, gen, states=4 if b["domain"] == "factorial" else 1)
            if b["mask"] is not None:
                b["available"].fill_(1)
                b["blur_prior"].zero_()
            model.set_noise(b["shot"], b["read"])
            tapped.clear()
            with torch.autocast("cuda", dtype=torch.float16):
                _, aux = model(
                    b["raw"],
                    None,
                    b["colors"],
                    b["wb"],
                    b["matrix"],
                    lens_offsets=b["field"],
                    prior_present=b["available"],
                    blur_sigma=b["blur_prior"],
                    sensor_frame=b.get("sensor_frame"),
                    saturation_cutoff=b["saturation_cutoff"],
                    return_aux=True,
                    return_gat=True,
                )
            feature = tapped.pop().float()
            origin, width = aux["anchor"], aux["span"]
            if isinstance(model, CameraStemGAT):
                origin = torch.zeros_like(width)
                if model.radiometry is not None:
                    noise = model.noise_scale(b["shot"], b["read"])[:, None, None, None]
                    origin, width = model.photometric_coordinates(noise)
            ideal = (signed_gat(b["target"], b["shot"], b["read"]) - origin) / width
            n, _, h, w = ideal.shape
            y = torch.randint(12, h - 12, (n, 2048), generator=gen, device="cuda")
            x = torch.randint(12, w - 12, (n, 2048), generator=gen, device="cuda")
            tix = torch.arange(n, device="cuda")[:, None]
            sample = feature.permute(0, 2, 3, 1)
            # Columns follow output.weight's input-channel, row, column convention.
            X = torch.stack(
                [sample[tix, y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], -1
            ).flatten(-2)
            if layer.bias is not None:
                X = torch.cat((X, torch.ones_like(X[:, :, :1])), 2)
            Y = ideal.permute(0, 2, 3, 1)[tix, y, x]
            valid = (
                torch.ones_like(Y)
                if b["mask"] is None
                else b["mask"].permute(0, 2, 3, 1)[tix, y, x].float()
            )
            # Equalize crop leverage across exposure/noise and damp heavy saturation tails.
            mag = (Y.square() * valid).sum(1) / valid.sum(1).clamp_min(1)
            scale = (mag + 0.015**2).sqrt()
            wt = valid / (
                scale[:, None].square() * (1 + (Y / (4 * scale[:, None])).square()).sqrt()
            )
            X = X.reshape(-1, d).double()
            errors = (Y.reshape(-1, 3).double() - X @ old.double().T).T
            wx = X[None] * wt.reshape(-1, 3).T.double()[:, :, None]
            gram += wx.transpose(1, 2) @ X
            rhs += wx.transpose(1, 2) @ errors[:, :, None]
            domains[b["domain"]] = domains.get(b["domain"], 0) + n
    hook.remove()
    ridge = 0.001 * torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1).clamp_min(1))
    solution = old + torch.linalg.solve(gram + ridge, rhs).squeeze(-1).float()
    state = {k: v.detach().half().cpu().contiguous() for k, v in model.state_dict().items()}
    state[layer_name + ".weight"][:3] = (
        solution[:, : weights[0].numel()].reshape_as(weights).half().cpu()
    )
    if layer.bias is not None:
        state[layer_name + ".bias"][:3] = solution[:, -1].half().cpu()
    with safe_open(a.checkpoint, framework="pt") as f:
        md = f.metadata()
    md.update(
        weights="EMA with fitted RGB head",
        output_fit_parent=digest,
        weight_intervention="fixed-feature ridge fit of RGB head on training observations",
    )
    weight = out / "fitted.safetensors"
    save_file(state, str(weight), metadata=md)
    (out / "fit.json").write_text(
        json.dumps(
            dict(
                parent=digest,
                checkpoint=sha(weight),
                seconds=time.perf_counter() - t,
                source=sha(Path(__file__)),
                batches=a.batches,
                domains=domains,
                indices={k: v.index_sha for k, v in bank.items()},
                coefficient_change_rms=float((solution - old).square().mean().sqrt()),
                feature_count=d,
                layer=layer_name,
                random_seed=316729,
                pixels_per_crop=2048,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
