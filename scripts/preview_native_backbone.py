"""Small source-matched learning curve for the native backbone trainers."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from benchmark_sensor_backbones import CALIBRATION, ROOT, WEIGHTS, digest, initialize
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch

from demosaic.precision import ieee_fp32
from demosaic.unified_backbone import NativeSensorBackbone
from demosaic.unified_inference import load_unified


def selected_records(records):
    # Seven conditions on the same 16 photographs, four Bayer patterns
    # across the four batches. Include one frozen acquisition per camera scene.
    photos = defaultdict(list)
    cameras = {}
    for record in records:
        ctx = record["context"]
        if record["stage"] == "photo":
            if any(k.startswith("synthetic-") for k in ctx["ids"]):
                continue
            photos[(tuple(ctx["ids"]), ctx["pattern"])].append(record)
        else:
            cameras.setdefault((record["stage"], ctx["scene"]), record)
    ids = sorted({key for key, _ in photos})
    selected = np.random.default_rng(317521).choice(len(ids), 4, replace=False)
    result = []
    for i, pattern in zip(selected, ("BGGR", "GRBG", "GBRG", "RGGB"), strict=True):
        group = photos[(ids[i], pattern)]
        if len(group) != 7:
            raise ValueError("Incomplete development group")
        result.extend(group)
    return result + list(cameras.values())


def main():
    evaluator_sha = digest(__file__)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--hidden-precision",
        choices=("fp32", "fp16", "bf16"),
        default="fp32",
        help="Evaluate a trained EMA with mixed-precision inference and FP32 scoring",
    )
    p.add_argument(
        "--rgb-donor",
        choices=("nafnet", "xrestormer", "nafx"),
        help="Measure the original RGB denoising weights inside the calibrated Bayer model",
    )
    p.add_argument(
        "--fitted-initialization",
        type=Path,
        help="Measure a training-only RGB head calibration before any AdamW update",
    )
    p.add_argument(
        "--zero-head",
        action="store_true",
        help="Measure the common signed-GAT Malvar starting prediction on the same observations",
    )
    p.add_argument(
        "--without-added-blocks",
        action="store_true",
        help="Bypass the six second NAF-X blocks at otherwise identical trained weights",
    )
    p.add_argument(
        "--restore-initial",
        choices=("rgb", "features"),
        help="Restore the warm-start RGB weights or the weights upstream of them",
    )
    a = p.parse_args()
    if digest(CANONICAL) != INDEX_SHA:
        raise ValueError("Canonical observation manifest changed")
    root = Path("docs/results/circular-pupil-576")
    circular = json.loads((root / "primary.json").read_text())
    rows = root / "primary-rows.jsonl.gz"
    if (
        digest(rows) != circular["observations_sha256"]
        or digest(CALIBRATION) != circular["checkpoint"]["sha256"]
    ):
        raise ValueError("Circular-pupil reference mismatch")
    with gzip.open(rows, "rt") as f:
        ref = {(r["input_sha256"], r["id"]): r for r in map(json.loads, f)}
    intervention = None
    if a.fitted_initialization and not a.rgb_donor:
        p.error("--fitted-initialization requires --rgb-donor")
    if a.without_added_blocks and (a.rgb_donor or a.zero_head):
        p.error("--without-added-blocks requires a trained two-block checkpoint on its own")
    if a.rgb_donor:
        if a.zero_head or a.checkpoint.resolve() != (ROOT / WEIGHTS[a.rgb_donor]).resolve():
            p.error("--rgb-donor requires its unmodified upstream checkpoint")
        model, _ = initialize(a.rgb_donor, device=a.device)
        model.eval()
        binding = {"loaded_sha256": digest(a.checkpoint), "step": 0, "backbone": a.rgb_donor}
        intervention = "original RGB donor residual"
        if a.fitted_initialization:
            from safetensors.torch import load_file

            from demosaic.backbones.native_warm import configure

            fit = json.loads(a.fitted_initialization.read_text())
            head_file = a.fitted_initialization.with_suffix(".safetensors")
            if fit["family"] != a.rgb_donor or fit["weights_sha256"] != digest(head_file):
                raise ValueError("Initialization calibration differs")
            configure(model, naf_tail=fit["naf_tail"])
            head = model.backbone.ending if a.rgb_donor == "nafnet" else model.backbone.output
            head.load_state_dict(load_file(head_file), strict=True)
            binding.update(
                calibration_sha256=digest(a.fitted_initialization), head_sha256=digest(head_file)
            )
            intervention = "training-only calibrated RGB residual before optimizer updates"
    else:
        model, binding, _ = load_unified(a.checkpoint, digest(a.checkpoint), device=a.device)
    if a.restore_initial:
        from backbone_training_data import SEED
        from safetensors.torch import load_file

        from demosaic.backbones.native_warm import configure

        if a.rgb_donor or a.without_added_blocks or a.zero_head:
            p.error("--restore-initial requires an otherwise unmodified trained checkpoint")
        recipe_path = a.checkpoint.parent / "recipe.json"
        recipe = json.loads(recipe_path.read_text())
        snapshot = json.loads(a.checkpoint.with_suffix(".json").read_text())
        if (
            snapshot["recipe"] != digest(recipe_path)
            or snapshot["sha256"] != binding["loaded_sha256"]
            or "headfit_sha256" not in recipe
        ):
            raise ValueError("Checkpoint and warm-start recipe differ")
        fit = ROOT / "warm-calibration" / f"{model.family}-{recipe['naf_tail']}.json"
        head_file = fit.with_suffix(".safetensors")
        if (
            digest(fit) != recipe["headfit_sha256"]
            or digest(head_file) != recipe["head_weight_sha256"]
        ):
            raise ValueError("Initial head differs from the original warm start")
        name = "ending" if model.family == "nafnet" else "output"
        if a.restore_initial == "rgb":
            getattr(model.backbone, name).load_state_dict(load_file(head_file))
        else:
            torch.manual_seed(SEED)
            initial, _ = initialize(model.family, device=a.device)
            configure(initial, naf_tail=recipe["naf_tail"], shallow_blocks=recipe["shallow_blocks"])
            getattr(initial.backbone, name).load_state_dict(
                getattr(model.backbone, name).state_dict()
            )
            model = initial.eval()
        binding.update(
            initialization_donor_sha256=recipe["donor"],
            initial_head_sha256=digest(head_file),
            training_recipe_sha256=digest(recipe_path),
        )
        intervention = f"restore initial {a.restore_initial} weights at fixed EMA"
    if a.without_added_blocks:
        if (
            not isinstance(model, NativeSensorBackbone)
            or model.family != "nafx"
            or not getattr(model, "custom_native_trunk", False)
        ):
            p.error("--without-added-blocks requires the two-block NAF-X architecture")
        for stages in (model.backbone.enc, model.backbone.dec):
            for i in range(3):
                stages[i][1] = torch.nn.Identity()
        intervention = "bypass the six second NAF-X blocks at fixed weights"
    if a.zero_head:
        if not isinstance(model, NativeSensorBackbone):
            p.error("The zero-head control requires a native sensor backbone")
        tail = model.backbone.ending if hasattr(model.backbone, "ending") else model.backbone.output
        torch.nn.init.zeros_(tail.weight)
        if tail.bias is not None:
            torch.nn.init.zeros_(tail.bias)
        intervention = "zero RGB residual head"
    precision = f"{a.device.upper()} IEEE FP32"
    if a.hidden_precision != "fp32":
        if a.device != "cuda" or intervention is not None:
            p.error("--hidden-precision requires an unmodified trained CUDA checkpoint")
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[a.hidden_precision]
        model.forward = torch.autocast("cuda", dtype=dtype)(model.forward)
        precision = f"CUDA {a.hidden_precision.upper()} hidden trunk, FP32 physics and metrics"
        intervention = "mixed-precision inference"
    scores = defaultdict(list)
    observations = []
    with torch.inference_mode(), ieee_fp32():
        for r in selected_records(json.loads(CANONICAL.read_text())["records"]):
            if digest(r["arrays"]["path"]) != r["arrays"]["sha256"]:
                raise ValueError("Changed observation")
            for row in _primary_batch(model, r, device=a.device):
                stage = row["stage"]
                metric = "srgb_psnr" if stage == "photo" else "sensor_psnr"
                ours = row["metrics"][metric]
                parent = ref[(row["input_sha256"], row["id"])]["metrics"][metric]
                cond = row.get("condition", row.get("scene"))
                key = (
                    stage
                    if stage != "photo"
                    else ("ordinary" if cond not in ("highlights", "adc-only") else cond)
                )
                scores[key].append((ours, parent))
                observations.append(
                    {
                        "stage": stage,
                        "condition": cond,
                        "id": row["id"],
                        "input_sha256": row["input_sha256"],
                        "candidate": ours,
                        "circular_pupil": parent,
                    }
                )
    summary = {}
    for k, pairs in scores.items():
        ours, parent = np.mean(pairs, axis=0)
        summary[k] = {
            "observations": len(pairs),
            "candidate": ours,
            "circular_pupil": parent,
            "delta_db": ours - parent,
        }
    result = {
        "checkpoint": binding,
        "reference": circular["checkpoint"],
        "canonical": INDEX_SHA,
        "scope": "16-photo learning-curve subset; one acquisition per known/unseen scene",
        "precision": precision,
        "intervention": intervention,
        "evaluator_sha256": evaluator_sha,
        "summary": summary,
        "rows": observations,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(a.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
