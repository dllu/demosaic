"""Measure how the NAF final feature transform transmits the actual restoration-loss gradient."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from backbone_training_data import DOMAINS, StageOne
from benchmark_sensor_backbones import digest
from train_native_backbone import objective

from demosaic.unified_inference import load_unified


def through_detector(model, b):
    model.set_noise(b["shot"], b["read"])
    seen = {}

    def capture_pre(layer, inputs, output):
        seen["pre"] = output.detach().float()

    transforms = {}
    with model.backbone.decoders[-1].register_forward_hook(capture_pre):
        for kind in ("tanh", "asinh"):

            def head_input(layer, inputs, name=kind):
                pre = seen["pre"]
                if name == "tanh":
                    h = pre.clamp(-32, 32).tanh()
                    slope = (1 - h.square()) * (pre.abs() < 32)
                else:
                    h, slope = pre.asinh(), torch.rsqrt(1 + pre.square())
                seen.update(h=h.requires_grad_(True), slope=slope)
                return (h,)

            with model.backbone.ending.register_forward_pre_hook(head_input):
                z = model(
                    b["raw"],
                    None,
                    b["colors"],
                    b["wb"],
                    b["matrix"],
                    saturation_cutoff=b["saturation_cutoff"],
                    return_gat=True,
                )
                loss = objective(z, b)
                g = torch.autograd.grad(loss, seen["h"])[0]
            energy = g.square().sum()
            slope = seen["slope"]
            transforms[kind] = {
                "objective": loss.item(),
                "incoming_gradient_rms": g.square().mean().sqrt().item(),
                "upstream_gradient_rms_ratio": ((g * slope).square().sum() / energy).sqrt().item(),
                "derivative_below_0.01": (slope < 0.01).float().mean().item(),
                "incoming_gradient_energy_at_slope_below_0.01": (g.square() * (slope < 0.01))
                .sum()
                .div(energy)
                .item(),
            }
    return transforms


def detector_audit(model, bank):
    """Differentiate through the real quantization-only projection and censored loss."""
    model.requires_grad_(False)
    rows, used = [], defaultdict(int)
    for step in range(70101, 70601):
        if DOMAINS[(step - 1) % len(DOMAINS)] != "photo":
            continue
        for offset in range(0, 32, 4):
            b = bank.batch(step, offset, 4, 192, 32)
            adc = bool(((b["shot"] == 0) & (b["read"] == 0)).all())
            clipped = (b["raw"] >= b["saturation_cutoff"]).float().mean().item()
            group = ("adc" if adc else "positive") + (
                "-clipped" if clipped >= 0.01 else "-ordinary"
            )
            if used[group] == 4:
                continue
            rows.append(
                {
                    "step": step,
                    "offset": offset,
                    "group": group,
                    "examples": 4,
                    "clipped_site_fraction": clipped,
                    "transforms": through_detector(model, b),
                }
            )
            used[group] += 1
            if len(rows) == 16:
                return rows
    raise ValueError(f"Incomplete quantization and clipping groups: {dict(used)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--detector-path",
        action="store_true",
        help="Include ADC-only and clipped photos through the actual detector projection",
    )
    args = p.parse_args()
    binding = digest(args.checkpoint)
    model, _, _ = load_unified(args.checkpoint, binding)
    if model.family != "nafnet":
        raise ValueError("Expected a NAFNet checkpoint")
    bank = StageOne()
    if args.detector_path:
        rows = detector_audit(model, bank)
        record = {
            "checkpoint": binding,
            "source": digest(__file__),
            "training_sources": bank.sources,
            "examples": sum(row["examples"] for row in rows),
            "rows": rows,
            "scope": "Four 192px training photo draws in each noise/clipping group. At least 1% saturated detector sites selects the clipped groups. The true FP32 sensor forward and objective run after the selected head input, including the ADC projection.",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        return
    seen = {}
    model.backbone.decoders[-1].register_forward_hook(lambda m, x, y: seen.update(pre=y.detach()))
    rows = []
    used = defaultdict(int)
    for step in range(70101, 70401):
        domain = DOMAINS[(step - 1) % 100]
        if used[domain] >= 4:
            continue
        b = bank.batch(step, 0, 4, 192, 32)
        if (b["shot"] <= 0).any():
            continue
        used[domain] += 1
        shot, read = (b[key].reshape(-1, 1, 1, 1) for key in ("shot", "read"))
        model.set_noise(shot, read)
        with torch.no_grad():
            z = model(
                b["raw"],
                None,
                b["colors"],
                b["wb"],
                b["matrix"],
                saturation_cutoff=b["saturation_cutoff"],
                return_gat=True,
            )
            _, span = model.exposure_coordinates(shot, read, model.noise_scale(shot, read))
            pre = seen["pre"].float()
            bounded = pre.clamp(-32, 32).tanh()
            base = model.backbone.ending(bounded)
        transforms = {}
        for name, h, slope in (
            ("tanh", bounded, (1 - bounded.square()) * (pre.abs() < 32)),
            ("asinh", pre.asinh(), torch.rsqrt(1 + pre.square())),
        ):
            h = h.detach().requires_grad_(True)
            loss = objective(z + span * (model.backbone.ending(h) - base), b)
            grad = torch.autograd.grad(loss, h)[0].float()
            norm = grad.square().sum().clamp_min(1e-20)
            transforms[name] = {
                "objective": loss.item(),
                "derivative_below_0.01": (slope < 0.01).float().mean().item(),
                "upstream_gradient_rms_ratio": ((grad * slope).square().sum() / norm).sqrt().item(),
                "incoming_gradient_energy_at_slope_below_0.01": (grad.square() * (slope < 0.01))
                .sum()
                .div(norm)
                .item(),
                "feature_rms": h.detach().square().mean().sqrt().item(),
            }
        rows.append({"step": step, "domain": domain, "examples": 4, "transforms": transforms})
        if len(rows) == 20:
            break
    report = {
        "checkpoint": binding,
        "source": digest(__file__),
        "training_sources": bank.sources,
        "examples": 4 * len(rows),
        "scope": "Fixed weights and identical training observations. The asinh intervention changes only the final feature mapping.",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Measured", report["examples"], "examples in", dict(used), flush=True)


if __name__ == "__main__":
    main()
