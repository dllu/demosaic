"""Synthetic forward/backward cost and gradient checks. No optimizer or private data."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
from nafnet_detail_data import acquire, stage_plan
from nafnet_directional_training import edge_chart
from paired_optical_training import optical_pair
from sensor_supervision import attach_mosaic_head, with_mosaic_loss
from train_nafnet_continuation import loss, predict
from train_nafnet_detail import supervised_extra
from unified_frame_training import calibrate_adc

from demosaic.backbones.native_nafnet import NAFBlock
from demosaic.directional_nafnet import DirectionalNAFNet, shrink
from demosaic.read_likelihood import ReadLikelihood
from demosaic.sensor_architecture import configure_sensor


def batch(kind, size, device, *, chart=False, general_geometry=False, paired_detail=False):
    g = torch.Generator(device=device).manual_seed(9711)
    if kind == "flat":
        from naf_sensor_training import native_labels
        from unified_training_data import native

        scene = torch.zeros(4, size, size, 3, device=device)
        shot, read = 0.0018, 8e-6
        raw, colors, wb, target, matrix = native(
            scene,
            size,
            g,
            shot,
            read,
            flat=True,
            return_matrix=True,
            sensor_radiance=True,
            natural_exposure=True,
            quantize=False,
        )
        b = native_labels(
            raw,
            colors,
            target,
            wb,
            matrix,
            raw.new_full((4,), shot),
            raw.new_full((4,), read),
            "flat",
        )
        calibrate_adc(b, g)
        return b
    if kind == "optical":
        photo = torch.randint(0, 65536, (2, 2 * size, 2 * size, 3), generator=g, device=device)
        if chart:
            photo = edge_chart(photo, g)
        b = optical_pair(
            photo, size, g, 0.00045, 4e-7, pupil_model="field", decentered=True, shared_psf=True
        )
        calibrate_adc(b, g, states=2)
        b["domain"] = "field"
        return b
    n = 1 if kind == "repeat" or paired_detail else 2
    return acquire(
        torch.rand(n, 3, size, size, device=device, generator=g) * 0.05,
        torch.tensor([[0, 1, 1, 2]], device=device).expand(n, -1),
        torch.ones(n, 3, device=device),
        torch.eye(3, device=device).expand(n, -1, -1),
        (0.0018, 8e-6),
        g,
        None,
        repeat=kind == "repeat",
        offsets=g,
        fine=kind == "fine",
        paired_detail=paired_detail and kind == "fine",
        general_geometry=general_geometry,
        pedestal=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--recompute", action="store_true")
    cfg = json.loads(Path("configs/nafnet-detail.json").read_text())
    p.add_argument(
        "--stage",
        choices=(
            "film",
            "profiles",
            *cfg["sensor_trials"],
            *cfg["learned_trials"],
            *cfg["capacity_trials"],
            *cfg["refinement_trials"],
            *cfg["conditional_trials"],
            *cfg["recovery_trials"],
        ),
        default="film",
    )
    args = p.parse_args()
    device = "cpu" if args.cpu else "cuda"
    fp32 = args.cpu or torch.cuda.get_device_capability()[0] < 8
    torch.manual_seed(832516)
    torch.set_num_threads(2)
    plan = stage_plan(cfg, args.stage)
    model = DirectionalNAFNet(ReadLikelihood(0.00075, 3.0))
    shrink(model, plan["student_blocks"])
    if "sensor_architecture" in plan:
        configure_sensor(model, plan["sensor_architecture"])
        if plan["mosaic_weight"]:
            attach_mosaic_head(model)
    if "pool_windows" in plan:
        model.set_pool_windows(plan["pool_windows"])
    # Synthetic weights lack the parent's learned nonzero residual gains.
    for layer in model.backbone.modules():
        if hasattr(layer, "beta"):
            torch.nn.init.constant_(layer.beta, 0.1)
    model.joint_bound = True
    model.set_radiometry([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    model.set_electron_anchors([[1.0e-5, 2.0e-9], [0.0035, 1.9e-5]])
    model.to(device=device, memory_format=torch.channels_last)
    optical = batch("optical", 48, device)
    optical["benchmark_fp32"] = fp32
    with torch.no_grad():
        before = predict(model, optical, True)
        model.enable_stage_film()
        model.to(device=device, memory_format=torch.channels_last)
        after = predict(model, optical, True)
        if not torch.equal(before, after):
            raise ValueError("FiLM initialization changed the forward pass")
    quality = None
    if "tile_context" in plan:
        from demosaic.naf_context import attach_context

        attach_context(model, plan["tile_context"])
        model.to(device=device, memory_format=torch.channels_last)
        with torch.no_grad():
            if not torch.equal(after, predict(model, optical, True)):
                raise ValueError("Attention initialization changed the forward pass")
    if plan.get("quant_aware"):
        from nafnet_guidance import install_quantization

        install_quantization(model, plan["input_peaks"])
        model.to(device=device)
    if "dual_weight" in plan and not plan.get("head_only"):
        from nafnet_guidance import dual_risk, quality_prediction, quality_teacher

        quality = quality_teacher(plan["quality_sha256"], device)
    if plan.get("head_only"):
        model.requires_grad_(False)
        model.optical_head.requires_grad_(True)
        model.directional_head.requires_grad_(True)
    if args.recompute:
        from torch.utils.checkpoint import checkpoint

        for block in model.backbone.modules():
            if isinstance(block, NAFBlock):
                block.forward = partial(
                    checkpoint, block.forward, use_reentrant=False, preserve_rng_state=False
                )
    print(
        json.dumps(
            {
                "device": "cpu" if args.cpu else torch.cuda.get_device_name(),
                "recompute": args.recompute,
                "torch": str(torch.__version__),
                "exact_init": True,
                "stage": args.stage,
                "fp32": fp32,
                "parameters": sum(p.numel() for p in model.parameters()),
            }
        ),
        flush=True,
    )

    def extra(z, b, stages=None):
        value = supervised_extra(z, b, plan, stages)
        if quality is not None and b["domain"] == "repeat":
            value = value + plan["dual_weight"] * dual_risk(
                z, b, quality_prediction(quality, b), z.detach()
            )
        return value

    for size in [48] if args.cpu else [256, 320]:
        kinds = ["repeat", "fine", "optical"]
        if "flat_highpass_weight" in plan:
            kinds.append("flat")
        if plan.get("head_only"):
            kinds = ["optical"]
        for kind in kinds:
            b = batch(
                kind,
                size,
                device,
                chart="profile_weight" in plan,
                general_geometry=plan.get("general_geometry", False),
                paired_detail="paired_detail_weight" in plan or "phase_weight" in plan,
            )
            b["benchmark_fp32"] = fp32
            times = []
            for i in range(1 if args.cpu else 5):
                model.zero_grad(set_to_none=True)
                if not args.cpu:
                    torch.cuda.synchronize()
                t = time.monotonic()
                cost = with_mosaic_loss(
                    model,
                    b,
                    plan.get("mosaic_weight"),
                    partial(loss, model, b, kind == "optical", extra=extra, preclamp=True),
                )
                cost.backward()
                if not args.cpu:
                    torch.cuda.synchronize()
                times.append(time.monotonic() - t)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            probe = (
                model.directional_head[-1]
                if plan.get("head_only")
                else model.backbone.encoders[0][0].film
            )
            grad = probe.weight.grad.abs().sum().item()
            modules = {}
            if hasattr(model, "innovation"):
                modules["innovation"] = model.innovation
            if hasattr(model, "tile_context") and not plan.get("head_only"):
                modules["attention"] = model.backbone.middle_blks.context
            if hasattr(model, "training_mosaic") and not plan.get("head_only"):
                modules["mosaic"] = model.training_mosaic
            if hasattr(model, "sensor_decoder"):
                head = model.sensor_decoder
                modules.update(edge=head.edge, fit=head.fit, context=head.context)
            gradients = {
                name: sum(
                    p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None
                )
                for name, module in modules.items()
                if module is not None
            }
            if kind == "optical" and any(v <= 0 for v in gradients.values()):
                raise ValueError(f"Missing sensor gradients {gradients}")
            if not (grad > 0 and torch.isfinite(cost)):
                raise ValueError("Missing modulation gradient or nonfinite loss")
            print(
                json.dumps(
                    {
                        "kind": kind,
                        "size": size,
                        "microbatch": 4,
                        "seconds": times,
                        "loss": cost.item(),
                        "grad_norm": norm.item(),
                        ("head_gradient" if plan.get("head_only") else "film_gradient"): grad,
                        "sensor_gradients": gradients,
                        "peak_gb": 0 if args.cpu else torch.cuda.max_memory_allocated() / 1e9,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
