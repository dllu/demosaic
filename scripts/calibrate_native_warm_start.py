"""Fit the initial RGB convolution on training observations and measure NAF feature saturation."""

import argparse
import json
from pathlib import Path

import torch
from backbone_training_data import DOMAINS, SEED, StageOne
from benchmark_sensor_backbones import ROOT, digest, initialize
from safetensors.torch import save_file
from torch.nn import functional as F

from demosaic.backbones.native_warm import configure
from demosaic.cfa import malvar
from demosaic.unified_gat import signed_gat


def fit(family, tail_type, directory):
    torch.manual_seed(SEED)
    model, _ = initialize(family)
    configure(model, naf_tail=tail_type)
    model.eval()
    head = model.backbone.ending if family == "nafnet" else model.backbone.output
    original = head.weight.detach().clone()
    original_bias = None if head.bias is None else head.bias.detach().clone()
    bank = StageOne()
    seen = {}
    head.register_forward_pre_hook(lambda m, inputs: seen.update(hidden=inputs[0].detach()))
    if family == "nafnet":
        model.backbone.decoders[-1].register_forward_hook(
            lambda m, xs, y: seen.update(pre=y.detach())
        )
    sets = [[], []]
    sources = []
    for step in range(70001, 70101):
        if DOMAINS[(step - 1) % 100] not in ("photo", "native", "pixelshift", "flat"):
            continue
        b = bank.batch(step, 0, 4, 192, 32)
        if b["mask"] is not None or (b["shot"] <= 0).any():
            continue
        shot, read = (b[k].reshape(-1, 1, 1, 1) for k in ("shot", "read"))
        model.set_noise(shot, read)
        model(
            b["raw"],
            None,
            b["colors"],
            b["wb"],
            b["matrix"],
            saturation_cutoff=b["saturation_cutoff"],
            return_gat=True,
        )
        anchor = malvar(signed_gat(b["raw"], shot, read), b["colors"], torch.ones_like(b["wb"]))
        _, span = model.exposure_coordinates(shot, read, model.noise_scale(shot, read))
        target = (signed_gat(b["target"], shot, read) - anchor) / span
        # The same native, unsaturated/everyday and HDR training images and sampling sites
        # are used for both feature transforms. Keep every fourth batch for a fit check.
        h, w = target.shape[-2:]
        gen = torch.Generator(device="cuda").manual_seed(SEED + step)
        y = torch.randint(8, h - 8, (512,), device="cuda", generator=gen)
        x = torch.randint(8, w - 8, (512,), device="cuda", generator=gen)
        hidden = seen["hidden"].float()
        cols = torch.stack(
            [hidden[:, :, y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], dim=2
        )
        features = cols.flatten(1, 2).transpose(1, 2)
        if original_bias is not None:
            features = F.pad(features, (0, 1), value=1)
        pre = seen.get("pre")
        act = (
            None
            if pre is None
            else pre[:, :, y, x].float().clamp(-65535, 65535).flatten()[::16].cpu()
        )
        sets[int(len(sources) % 4 == 3)].append(
            (
                features.flatten(0, 1).cpu(),
                target[:, :, y, x].transpose(1, 2).reshape(-1, 3).cpu(),
                act,
            )
        )
        sources.append({"step": step, "offset": 0, "domain": b["domain"]})
        if len(sources) == 32:
            break
    coeff = original.flatten(1).T
    if original_bias is not None:
        coeff = torch.cat((coeff, original_bias[None]))

    def arrays(rows):
        return (torch.cat([r[i] for r in rows]).to("cuda", torch.float64) for i in (0, 1))

    x, y = arrays(sets[0])
    predicted = x @ coeff.double()
    scale = ((predicted * y).sum() / predicted.square().sum().clamp_min(1e-20)).clamp(0, 1)
    if family == "nafx":
        cov = x.T @ x
        ridge = 0.0001 * cov.diag().mean()
        correction = torch.linalg.solve(cov + torch.eye(len(cov), device=x.device) * ridge, x.T @ y)
        method = "3x3 ridge on the existing new RGB head"
    else:
        correction = scale * coeff
        method = "single fitted multiplier on the complete pretrained RGB head"

    def mse(a):
        return a.square().mean().item()

    def scores(xx, yy):
        return {
            "zero": mse(yy),
            "original": mse(xx @ coeff.double() - yy),
            "fitted": mse(xx @ correction.double() - yy),
        }

    data = {
        "family": family,
        "naf_tail": tail_type,
        "method": method,
        "seed": SEED,
        "sources": bank.sources,
        "batches": sources,
        "examples": len(sources) * 4,
        "fit_sites": len(x),
        "donor_scale": scale.item(),
        "validation": "Every fourth training batch reserved for the fit check; external evaluations stay held out",
        "fit_normalized_signed_gat_mse": scores(x, y),
        "check_normalized_signed_gat_mse": scores(*arrays(sets[1])),
        "original_weight_rms": original.square().mean().sqrt().item(),
        "source": digest(__file__),
    }
    if family == "nafnet":
        pre = torch.cat([r[2] for group in sets for r in group])
        slopes = (
            (1 - pre.clamp(-32, 32).tanh().square()) * (pre.abs() < 32)
            if tail_type == "tanh"
            else torch.rsqrt(1 + pre.square())
        )
        data["final_features"] = {
            "abs_quantiles_50_95_99": pre.abs().quantile(torch.tensor([0.5, 0.95, 0.99])).tolist(),
            "derivative_quantiles_01_05_50": slopes.quantile(
                torch.tensor([0.01, 0.05, 0.5])
            ).tolist(),
            "derivative_below_0.01": (slopes < 0.01).float().mean().item(),
            "abs_above_32": (pre.abs() > 32).float().mean().item(),
        }
    weight = correction[: original.numel() // 3].T.reshape_as(original).float().contiguous().cpu()
    values = {"weight": weight}
    if original_bias is not None:
        values["bias"] = correction[-1].float().contiguous().cpu()
    data["fitted_weight_rms"] = weight.square().mean().sqrt().item()
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{family}-{tail_type}"
    path = directory / (name + ".safetensors")
    save_file(values, path)
    data["weights_sha256"] = digest(path)
    (directory / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(
        name,
        data["donor_scale"],
        data["check_normalized_signed_gat_mse"],
        data.get("final_features"),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=("nafnet", "nafx", "xrestormer"))
    ap.add_argument("--naf-tail", choices=("tanh", "asinh"), default="tanh")
    ap.add_argument("--directory", type=Path, default=ROOT / "warm-calibration")
    a = ap.parse_args()
    with torch.inference_mode():
        fit(a.family, a.naf_tail, a.directory)
