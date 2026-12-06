"""Time two forward sizes on identical 32-image optimizer batches, including their gradients."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from backbone_training_data import DOMAINS, StageOne
from benchmark_sensor_backbones import digest
from train_native_backbone import compile_blocks, forward_losses, kernel_policy

from demosaic.unified_inference import load_unified


def replay(model, batches, group):
    times = []
    for _ in range(4):
        model.zero_grad(set_to_none=True)
        outputs, losses = [], []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for i in range(0, len(batches), group):
            y, terms = forward_losses(model, batches[i : i + group])
            loss = terms[0] if len(terms) == 1 else torch.stack(terms).sum()
            (loss / len(batches)).backward()
            losses.extend(t.detach() for t in terms)
            outputs.append(y.detach())
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    record = {
        "forward_examples": 4 * group,
        "first_seconds": times[0],
        "warm_seconds": times[1:],
        "loss": torch.stack(losses).mean().item(),
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    gradients = {
        n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None
    }
    return torch.cat(outputs).cpu(), gradients, record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    receipt = json.loads(args.checkpoint.with_suffix(".json").read_text())
    model = load_unified(args.checkpoint, receipt["sha256"])[0].train()
    recipe = args.checkpoint.parent / "recipe.json"
    if digest(recipe) != receipt["recipe"]:
        raise ValueError("Checkpoint belongs to a different optimizer recipe")
    kernels = kernel_policy(model.family)
    if kernels["compiled"]:
        compile_blocks(
            model,
            strict_casts=kernels["strict_casts"],
            gated_only=kernels["gated_only"],
            ffn_only=kernels["ffn_only"],
        )
    bank = StageOne()
    report = {
        "checkpoint_sha256": receipt["sha256"],
        "recipe_sha256": receipt["recipe"],
        "source_sha256": digest(__file__),
        "trainer_sha256": digest(Path(__file__).with_name("train_native_backbone.py")),
        "kernel_policy": kernels,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "training_sources": bank.sources,
        "scope": "Resident 32-image, 192px photo batches. Fixed EMA, no AdamW update. Four-image data draws and per-draw losses throughout. Four/eight/four forward/backward timing excludes data generation, warmup and CPU gradient comparison.",
        "cases": {},
    }
    for step in range(151, 351):
        if DOMAINS[(step - 1) % len(DOMAINS)] != "photo":
            continue
        batches = [bank.batch(step, offset, 4, 192, 32) for offset in range(0, 32, 4)]
        zero = int((torch.cat([b["shot"] for b in batches]) == 0).sum())
        case = "mixed_adc" if zero else "positive_noise"
        if case in report["cases"] or zero == 32:
            continue
        rows = []
        for group in (1, 2, 1):
            y, grad, row = replay(model, batches, group)
            if not rows:
                reference, reference_grad = y, grad
            else:
                if grad.keys() != reference_grad.keys():
                    raise ValueError("Different gradient coverage")
                energy = sum(v.square().sum().item() for v in reference_grad.values())
                delta = sum((v - reference_grad[k]).square().sum().item() for k, v in grad.items())
                row.update(
                    relative_gradient_l2=(delta / energy) ** 0.5,
                    output_rms_signed_gat=(reference - y).square().mean().sqrt().item(),
                    relative_objective=abs(row["loss"] / rows[0]["loss"] - 1),
                )
            rows.append(row)
            print(case, row, flush=True)
        speedup = min(median(rows[i]["warm_seconds"]) for i in (0, 2)) / median(
            rows[1]["warm_seconds"]
        )
        report["cases"][case] = {
            "step": step,
            "zero_noise_examples": zero,
            "speedup": speedup,
            "rows": rows,
        }
        if len(report["cases"]) == 2:
            break
    if len(report["cases"]) != 2:
        raise ValueError("Incomplete positive-noise and mixed-ADC timing")
    report["use_eight"] = all(
        case["speedup"] > 1.08
        and case["rows"][1]["output_rms_signed_gat"] < 2e-4
        and case["rows"][1]["relative_gradient_l2"] < 0.02
        and case["rows"][1]["relative_objective"] < 0.001
        for case in report["cases"].values()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print("Grouped forward selected:", report["use_eight"], flush=True)


if __name__ == "__main__":
    main()
