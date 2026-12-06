"""Compare eager and compiled native-backbone gradients on frozen training observations."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from backbone_training_data import DOMAINS, StageOne
from benchmark_sensor_backbones import ROOT, digest

from demosaic.unified_backbone import DONORS


def main():
    from train_native_backbone import compile_blocks, objective

    from demosaic.unified_inference import load_unified

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=("xrestormer", "nafnet", "nafx"))
    ap.add_argument("output", type=Path)
    ap.add_argument("--step", type=int, default=50)
    policies = ap.add_mutually_exclusive_group()
    policies.add_argument(
        "--gated-only",
        action="store_true",
        help="Compile only the hybrid's native gated-convolution stages",
    )
    policies.add_argument(
        "--ffn-only",
        action="store_true",
        help="Compile only the X-Restormer convolutional feed-forward networks",
    )
    policies.add_argument(
        "--strict-casts",
        action="store_true",
        help="Preserve eager BF16 truncation between fused operations",
    )
    a = ap.parse_args()
    if a.gated_only and (a.family != "nafx" or a.strict_casts):
        ap.error("--gated-only measures the NAF-X shallow blocks with default compiler arithmetic")
    if a.ffn_only and a.family != "xrestormer":
        ap.error("--ffn-only measures the X-Restormer feed-forward networks")
    ck = ROOT / a.family / f"{a.family}-{a.step:06d}.safetensors"
    receipt = json.loads(ck.with_suffix(".json").read_text())
    model = load_unified(ck, receipt["sha256"])[0].train()
    bank = StageOne()
    cases = {}
    for label, domain, size in (
        ("photo192", "photo", 192),
        ("paired256", "paired", 256),
        ("photo320", "photo", 320),
    ):
        # Both architectures receive these same examples, at the two dominant train shapes.
        step = next(i for i in range(51, 151) if DOMAINS[(i - 1) % len(DOMAINS)] == domain)
        cases[label] = (step, bank.batch(step, 0, 4, size, 32))
    report = {
        "ffn_only": a.ffn_only,
        "gated_only": a.gated_only,
        "strict_casts": a.strict_casts,
        "family": a.family,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "checkpoint": receipt["sha256"],
        "donor": DONORS[a.family],
        "training_inventories": bank.sources,
        "block_implementation": {
            str(p): digest(p)
            for p in (
                Path("src/demosaic/backbones/restormer.py"),
                Path("src/demosaic/backbones/native_nafnet.py"),
                Path("src/demosaic/backbones/native_nafx.py"),
            )
        },
        "benchmark": digest(__file__),
        "objective_source": digest("scripts/train_native_backbone.py"),
        "runs": [],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    saved = {}
    for compiled in (False, True):
        if compiled:
            compile_blocks(
                model, strict_casts=a.strict_casts, gated_only=a.gated_only, ffn_only=a.ffn_only
            )
        for label, (step, b) in cases.items():
            times = []
            model.set_noise(b["shot"], b["read"])
            for _ in range(4):
                model.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = monotonic()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(
                        b["raw"],
                        None,
                        b["colors"],
                        b["wb"],
                        b["matrix"],
                        saturation_cutoff=b["saturation_cutoff"],
                        return_gat=True,
                    )
                loss = objective(output, b)
                loss.backward()
                torch.cuda.synchronize()
                times.append(monotonic() - start)
            y = output.detach().cpu()
            grads = {
                n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None
            }
            record = {
                "compiled": compiled,
                "case": label,
                "domain": b["domain"],
                "step": step,
                "native_size": list(output.shape[-2:]),
                "microbatch": len(output),
                "first_seconds": times[0],
                "warm_seconds": times[1:],
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "objective": loss.item(),
            }
            if not compiled:
                saved[label] = y, grads
            else:
                base, previous = saved.pop(label)
                if set(grads) != set(previous):
                    raise ValueError("Different trainable gradient set")
                norm = sum(p.double().square().sum().item() for p in previous.values())
                delta = sum(
                    (v - previous[n]).double().square().sum().item() for n, v in grads.items()
                )
                record.update(
                    relative_gradient_l2=(delta / max(norm, 1e-30)) ** 0.5,
                    signed_gat_output_rms=(y - base).square().mean().sqrt().item(),
                )
            report["runs"].append(record)
            if compiled:
                eager = next(r for r in report["runs"] if not r["compiled"] and r["case"] == label)
                record["speedup"] = median(eager["warm_seconds"]) / median(record["warm_seconds"])
                record["relative_loss_change"] = abs(
                    record["objective"] - eager["objective"]
                ) / max(abs(eager["objective"]), 1e-10)
            compared = [r for r in report["runs"] if r["compiled"]]
            if len(compared) >= 2:
                accepted = all(
                    r["speedup"] > 1.10
                    and r["relative_gradient_l2"] < 0.03
                    and r["relative_loss_change"] < 0.005
                    and r["signed_gat_output_rms"] < 0.001
                    for r in compared
                )
                if not accepted or len(compared) == len(cases):
                    report["use_compiled"] = accepted
                    report["unmeasured_compiled_cases"] = sorted(
                        set(cases) - {r["case"] for r in compared}
                    )
                report["selection_rule"] = (
                    "All three real-loss cases: >10% speedup, <3% relative gradient L2, <0.5% relative objective change and <0.001 signed-GAT RMS."
                )

            print(record, flush=True)
            tmp = a.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(a.output)
            if report.get("use_compiled") is False:
                return


if __name__ == "__main__":
    main()
