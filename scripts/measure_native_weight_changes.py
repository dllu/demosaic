"""Measure displacement from each native learner's own initialization to its exported EMA."""

import argparse
import json
from math import sqrt
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest, initialize
from safetensors import safe_open
from safetensors.torch import load_file
from train_native_backbone import warm_groups

from demosaic.backbones.native_warm import configure


@torch.no_grad()
def measure(checkpoint):
    recipe_path = checkpoint.parent / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    snapshot = json.loads(checkpoint.with_suffix(".json").read_text())
    family = recipe["family"]
    if digest(checkpoint) != snapshot["sha256"] or snapshot["recipe"] != digest(recipe_path):
        raise ValueError(f"Checkpoint or training recipe changed: {checkpoint}")
    torch.manual_seed(recipe["seed"])
    model, _ = initialize(family, device="cpu")
    tail = recipe.get("naf_tail", "tanh")
    configure(model, naf_tail=tail, shallow_blocks=recipe.get("shallow_blocks", 1))
    head = model.backbone.ending if family == "nafnet" else model.backbone.output
    if "head_weight_sha256" in recipe:
        start = ROOT / "warm-calibration" / f"{family}-{tail}.safetensors"
        if digest(start) != recipe["head_weight_sha256"]:
            raise ValueError(f"Calibrated RGB weights changed: {start}")
        head.load_state_dict(load_file(start), strict=True)
    else:
        head.weight.zero_()
        if head.bias is not None:
            head.bias.zero_()
    names = {id(p): name for name, p in model.named_parameters()}
    result = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as saved:
        metadata = saved.metadata()
        if (
            metadata["weights"] != "EMA"
            or metadata["recipe"] != snapshot["recipe"]
            or int(metadata["step"]) != snapshot["step"]
            or metadata["donor"] != recipe["donor"]
        ):
            raise ValueError("Different training initialization or weight export")
        for group in warm_groups(model, head):
            count = 0
            initial_power = final_power = change_power = 0.0
            for param in group["params"]:
                initial = param.double()
                final = saved.get_tensor(names[id(param)]).double()
                if initial.shape != final.shape:
                    raise ValueError(f"Parameter shape changed: {names[id(param)]}")
                count += param.numel()
                initial_power += initial.square().sum().item()
                final_power += final.square().sum().item()
                change_power += (final - initial).square().sum().item()
            result[group["group_name"]] = {
                "parameters": count,
                "initial_rms": sqrt(initial_power / count),
                "ema_rms": sqrt(final_power / count),
                "change_rms": sqrt(change_power / count),
                "change_over_initial_norm": sqrt(change_power / initial_power)
                if initial_power
                else None,
            }
    return {
        "checkpoint_sha256": snapshot["sha256"],
        "recipe_sha256": snapshot["recipe"],
        "step": snapshot["step"],
        "donor_sha256": recipe["donor"],
        "initial_rgb_sha256": recipe.get("head_weight_sha256"),
        "groups": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    rows = {ck.stem: measure(ck) for ck in args.checkpoints}
    record = {
        "script_sha256": digest(__file__),
        "scope": "CPU float64 sums over all trainable weights and biases in each parameter group. The same grouping is applied to the original single-rate controls.",
        "checkpoints": rows,
    }
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
