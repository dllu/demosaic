"""Source-bound post Stage 2 updates with the independently fitted read likelihood."""

import argparse
import copy
import fcntl
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest
from nafnet_block_screen import screen
from nafnet_continuation_data import CONFIG, frozen_photos, parent_endpoint, read
from nafnet_detail_data import DetailBatches, detail_risk, stage_plan
from nafnet_directional_training import (
    optical_batch,
    optical_profile_stages,
    optical_risk,
    rank_blocks,
)
from nafnet_guidance import phase_risk
from nafnet_refinement import flat_highpass, optical_tail, repeat_groups
from safetensors.torch import load_file
from sensor_supervision import attach_mosaic_head, with_mosaic_loss
from sensor_tail_training import SensorTailCalibration, fit_read_likelihood
from train_nafnet_continuation import loss, optimize, predict
from train_native_backbone import freeze_sources

from demosaic.directional_nafnet import DirectionalNAFNet, shrink
from demosaic.native_detail import DetailNAFNet
from demosaic.sensor_architecture import configure_sensor

DETAIL = Path("configs/nafnet-detail.json")
STUDENT_RECIPE = "88c308291a6a9bc5f625650298c91e6bfdc38ac7061e5ab5bfe774a58b436728"
STUDENT_STATE = "13026df1fe299ffbe49bdb3201dc6cb772959f0fe6d4a889308289d8f275d937"
OPTICAL_SAMPLING = "redraw undersized 2x optics sources by eligible manifest weights v1"


def bind_student_sampling(out, recipe, impl):
    """Keep the original optimizer binding. Record the repair in each new segment."""
    path = out / "recipe.json"
    if not path.exists() or digest(path) != STUDENT_RECIPE:
        return {**recipe, "optical_sampling": OPTICAL_SAMPLING}
    original = read(path)
    provenance = ("source_commit", "training_source_manifest")
    if recipe != {**original, **{k: recipe[k] for k in provenance}}:
        raise ValueError("Student recipe changed beyond the crop recovery")
    resume = out / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
    if state["recipe"] != STUDENT_RECIPE or state["step"] < 72000:
        raise ValueError("Expected student recovery at or after update 72000")
    repair = {
        "source_commit": recipe["source_commit"],
        "optical_sampling": OPTICAL_SAMPLING,
        "from_step": 72000,
        "optimizer_sha256": STUDENT_STATE,
    }
    if state["step"] == 72000:
        if digest(resume) != STUDENT_STATE:
            raise ValueError("Student recovery optimizer changed")
    else:
        last = json.loads((out / "segments.jsonl").read_text().splitlines()[-1])
        if (
            last["implementation"].get("recovery") != repair
            or last["implementation"]["manifest"] != impl["manifest"]
        ):
            raise ValueError("Student recovery implementation changed")
    impl["recovery"] = repair
    return original


def feature_taps(model, *, quarter=False):
    """Training patches make one pass through each pruned group."""
    features = {}
    groups = (
        (model.backbone.encoders[2], model.backbone.decoders[-3])
        if quarter
        else (model.backbone.encoders[-1], model.backbone.middle_blks)
    )
    for name, group in zip(("encoder", "middle"), groups, strict=True):

        def capture(module, inputs, output, key=name):
            features[key] = output

        group.register_forward_hook(capture)
    return features


def feature_risk(student, teacher):
    costs = []
    for key in ("encoder", "middle"):
        a = student.pop(key).float().clamp(-32, 32)
        b = teacher.pop(key).detach().float().clamp(-32, 32)
        # The overlap grid pads to 32 on the bottom and right. The teacher pads
        # to 16. Discard the student's extra cells for off-grid camera crops.
        a = a[..., : b.shape[-2], : b.shape[-1]]
        if a.shape != b.shape:
            raise ValueError("Mismatched distillation features")
        power = b.square().mean((1, 2, 3))
        costs.append(torch.log1p((a - b).square().mean((1, 2, 3)) / (power + 1e-6)))
    return torch.stack(costs).mean()


def teacher_weight(plan, step, optical, domain=None):
    if "teacher_fade" not in plan:
        return 1.0
    start, end = plan["teacher_fade"]
    if not 0 < start < end < plan["steps"]:
        raise ValueError("Expected a supervised phase after teacher fade")
    floor = plan.get("photo_teacher_floor", 0.0) if domain == "photo" else 0.0
    return 0.0 if optical else min(1.0, max(floor, (end - step) / (end - start)))


def supervised_extra(z, b, plan, stages=None):
    """Shared path for training and preflight, before optional teacher terms."""
    if b.get("optical_pair"):
        value = optical_risk(z, b, stages=stages, edge_weight=plan.get("edge_weight", 0.04))
        if "profile_weight" in plan:
            value = value + plan["profile_weight"] * optical_profile_stages(z, stages, b)
        if "normal_profile_weight" in plan:
            value = value + plan["normal_profile_weight"] * optical_tail(z, stages, b)
        return value
    if b["domain"] == "flat" and "flat_highpass_weight" in plan:
        return plan["flat_highpass_weight"] * flat_highpass(z, b)
    if b["domain"] not in ("strand", "repeat"):
        return 0.0
    strand = b["domain"] == "strand"
    weight = plan.get("strand_weight", 0.065) if strand else plan.get("repeat_weight", 0.10)
    risk = detail_risk(
        z,
        b,
        ring_loss=plan.get("ring_loss", False),
        multiscale=plan.get("shadow_curriculum", False),
    )
    if b.get("paired_detail") and "phase_weight" in plan:
        return weight * risk + plan["phase_weight"] * phase_risk(z, b)
    if b.get("paired_detail"):
        return weight * risk + plan["paired_detail_weight"] * repeat_groups(z, b)
    if not strand and "balanced_repeat_fraction" in plan:
        risk = torch.lerp(risk, repeat_groups(z, b), plan["balanced_repeat_fraction"])
    return weight * risk


def train(stage, until):
    cfg = read(DETAIL)
    data = read(CONFIG)
    plan = stage_plan(cfg, stage)
    selective = "teacher_sha256" in plan
    student = stage == "student" or selective
    torch.set_num_threads(3)
    torch.manual_seed(plan["seed"])
    torch.backends.cudnn.benchmark = False
    parent = ROOT / cfg["parent"]
    step = cfg["parent_step"]
    expected = cfg["parent_recipe_sha256"]
    if stage != "detail":
        upstream = cfg["detail" if stage == "directional" else "directional"]
        parent = ROOT / upstream["run_name"]
        step = upstream["steps"]
        expected = None
    ck, sha, previous, meta = parent_endpoint(parent, step, expected)
    if selective and sha != plan["teacher_sha256"]:
        raise ValueError("Selective block indices belong to a different teacher")
    if stage != "detail" and (
        any(previous.get(k) != v for k, v in upstream.items())
        or previous["sources"]["camera_linear"] != cfg["raw_receipt_sha256"]
    ):
        raise ValueError("Unexpected upstream recipe or native camera release")
    photos, release = frozen_photos(Path(data["corpus"]), data["release"], plan["seed"])
    path = Path(data["tail_calibration"])
    fit = read(path)
    if (
        digest(path) != previous["tail_calibration_sha256"]
        or fit["training_index"] != previous["sources"]["paired"]
        or release != previous["corpus"]
        or meta.get("native_naf_tail") != "tanh"
        or meta.get("native_optical_readout")
        != ("directional-v2" if student else "local-derivatives-v1")
    ):
        raise ValueError("Wrong input corpus, tail calibration or parent architecture")
    likelihood = fit_read_likelihood(fit)
    fitted = json.dumps(asdict(likelihood), sort_keys=True)
    if stage != "detail" and meta.get("native_detail_likelihood") != fitted:
        raise ValueError("Parent input likelihood differs")
    meta["native_detail_likelihood"] = fitted
    src = DetailBatches(photos, previous["sources"], SensorTailCalibration(fit, "cuda"), cfg)
    model = DetailNAFNet(likelihood) if stage == "detail" else DirectionalNAFNet(likelihood)
    weights = load_file(ck)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    permitted = (
        {"directional_head." + k for k in model.directional_head.state_dict()}
        if stage == "directional"
        else set()
    )
    if set(missing) != permitted or unexpected:
        raise ValueError("Unexpected warm start")
    del weights
    optical = partial(optical_batch, src, edge_chart_every=plan.get("edge_chart_every"))
    selection = None
    calibration = None
    if stage == "detail":
        model.optical_head.requires_grad_(False)
        objective = "stage-one + flats + four-read mean and variance + signed paired strand response and leakage"
        trainable = "full network except inherited optical head"
    else:
        import diffraction_training  # noqa: F401

        if stage == "directional":
            model.requires_grad_(False)
            model.optical_head.requires_grad_(True)
            model.directional_head.requires_grad_(True)
            meta["native_optical_readout"] = "directional-v2"
            objective = "shared-code optical + directional derivatives + edge envelope and true-field projection"
            trainable = "two optical heads"
        else:
            teacher = copy.deepcopy(model).requires_grad_(False).eval()
            teacher.set_radiometry(json.loads(meta["sensor_radiometry"]))
            teacher.set_electron_anchors(json.loads(meta["electron_anchors"]))
            teacher.to(device="cuda", memory_format=torch.channels_last)
            recipe_file = ROOT / plan["run_name"] / "recipe.json"
            if plan.get("screen_blocks"):
                calibration = (
                    read(recipe_file)["block_screen"]
                    if recipe_file.exists()
                    else screen(copy.deepcopy(teacher), src, plan)
                )
                selection = calibration["selected"]
            elif selective:
                selection = plan["student_blocks"]
            elif recipe_file.exists():
                selection = read(recipe_file)["student_blocks"]
            else:
                selection = rank_blocks(
                    teacher, (src.detail(i, 0, 4, 256, 24) for i in range(1, 17))
                )
            shrink(model, selection)
            meta["native_student"] = json.dumps(selection)
            objective = "75% mixed detail, 25% calibrated optics, same-input GAT distillation plus independent supervision"
            trainable = "student including optical heads"
            if selective:
                spec = plan.get("sensor_architecture")
                if spec:
                    configure_sensor(model, spec)
                    meta["native_sensor_architecture"] = json.dumps(spec, sort_keys=True)
                    if spec["decoder"] == "innovation":
                        objective += ", bounded learned Bayer innovation"
                    if plan["mosaic_weight"]:
                        attach_mosaic_head(model)
                        objective += ", training-only clean detector residual"
                        trainable += " and detector auxiliary"
                if plan.get("stage_film"):
                    model.enable_stage_film()
                    meta["native_stage_film"] = "sensor-v1"
                if "pool_windows" in plan:
                    model.set_pool_windows(plan["pool_windows"])
                    meta["native_pool_windows"] = json.dumps(plan["pool_windows"])
                quarter = bool(spec and spec["scales"] == 4)
                student_features = feature_taps(model, quarter=quarter)
                teacher_features = feature_taps(teacher, quarter=quarter)
                objective += (
                    ", quarter-resolution encoder and decoder feature distillation"
                    if quarter
                    else ", final encoder and bottleneck feature distillation"
                )
                if plan["joint_bound"]:
                    model.joint_bound = True
                    meta["native_optical_readout"] = "directional-bounded-v3"
                if "teacher_fade" in plan:
                    objective += ", both teacher terms fade on non-optical batches only"
                if plan.get("shadow_curriculum"):
                    objective += (
                        ", multiscale repeats, general strand geometry, pre/post-bound edge risk"
                        if plan.get("general_geometry")
                        else ", multiscale repeats, fine dark lattices, pre/post-bound edge risk"
                    )
                if "profile_weight" in plan:
                    objective += ", optical charts and linear base/final profile excursions"
                if "photo_teacher_floor" in plan:
                    objective += ", retain ordinary photo teacher floor"
                if "paired_detail_weight" in plan:
                    objective += (
                        ", two states x two independent reads on strands and natural texture"
                    )
                if "balanced_repeat_fraction" in plan:
                    objective += ", balance four-read risk by brightness and texture"
                if "normal_profile_weight" in plan:
                    objective += ", worst five percent of edge-normal profiles"
                if "flat_highpass_weight" in plan:
                    objective += ", exact flat high-pass green and opponent chroma residual"
    quality = None
    if "tile_context" in plan:
        from demosaic.naf_context import attach_context

        attach_context(model, plan["tile_context"])
        meta["native_tile_context"] = plan["tile_context"]
        objective += ", global bottleneck attention"
    if "warm_parent" in plan:
        # Restore the selected EMA after reconstructing its architecture. The
        # independent distillation teacher remains the frozen Directional model.
        warm = plan["warm_parent"]
        parent = ROOT / warm["run_name"]
        step = warm["step"]
        ck, sha, previous, upstream_meta = parent_endpoint(parent, step)
        if (
            sha != warm["sha256"]
            or any(
                previous[k] != plan[k]
                for k in ("teacher_sha256", "student_blocks", "sensor_architecture")
            )
            or previous.get("tile_context") != plan.get("tile_context")
        ):
            raise ValueError("The selected recovery parent changed")
        missing, unexpected = model.load_state_dict(load_file(ck), strict=False)
        auxiliary = (
            {"training_mosaic.weight", "training_mosaic.bias"} if plan["mosaic_weight"] else set()
        )
        if unexpected or set(missing) != auxiliary:
            raise ValueError("Incomplete recovery warm start")
        meta["recipe"] = upstream_meta["recipe"]
    if plan.get("head_only"):
        model.requires_grad_(False)
        model.optical_head.requires_grad_(True)
        model.directional_head.requires_grad_(True)
        objective = (
            "optical pairs and edge charts with frozen reconstruction and edge-normal tail risk"
        )
        trainable = "optical and directional heads only"
    else:
        if "phase_weight" in plan:
            objective += ", mean signed contrast and phase plus blank repeat variation"
        if "dual_weight" in plan:
            from nafnet_guidance import dual_risk, quality_prediction, quality_teacher

            quality = quality_teacher(plan["quality_sha256"], "cuda")
            objective += (
                ", cross-fitted Quality and Directional guidance on independent repeat reads"
            )
        if plan.get("quant_aware"):
            from nafnet_guidance import install_quantization

            install_quantization(model, plan["input_peaks"])
            meta["native_qat_peaks"] = json.dumps(plan["input_peaks"], sort_keys=True)
            objective += ", E4M3 straight-through deep pointwise operands"
    impl = freeze_sources()
    recipe = {
        **plan,
        "stage": stage,
        "family": "nafnet",
        "donor": meta["donor"],
        "calibration": {k: meta[k] for k in ("sensor_radiometry", "electron_anchors")},
        "parent_ema_sha256": sha,
        "parent_run": parent.name,
        "parent_step": step,
        "parent_recipe_sha256": meta["recipe"],
        "sources": src.sources,
        "tail_calibration_sha256": digest(path),
        "negative_only": True,
        "read_likelihood": asdict(likelihood),
        "corpus": release,
        "learning_rate": "linear warmup, stable, cosine decay",
        "objective": objective,
        "trainable": trainable,
        **({"student_blocks": selection} if selection is not None else {}),
        **({"block_screen": calibration} if calibration is not None else {}),
        "ema_decay": plan.get("ema_decay", 0.9995),
        "optimizer": "fresh AdamW (0.9,0.99), weight decay 0.0001, clip norm 10",
        "training_source_manifest": impl["manifest"],
        "source_commit": Path("REVISION").read_text().strip(),
    }
    if student:
        recipe = bind_student_sampling(ROOT / plan["run_name"], recipe, impl)

    def make_batch(step, *args):
        if plan.get("head_only"):
            b = optical(4 * step, *args)
        elif stage == "directional" or (student and step % 4 == 0):
            b = optical(step, *args)
        else:
            b = src.detail(
                step,
                *args,
                structured_noise=plan.get("structured_noise", False),
                curriculum=plan.get("shadow_curriculum", False),
                restore_photo_share=plan.get("restore_photo_share", False),
                general_geometry=plan.get("general_geometry", False),
                # Preserve independent backgrounds on alternating microbatches.
                paired_detail="paired_detail_weight" in plan
                or ("phase_weight" in plan and (args[0] // plan["micro"]) % 2 == 0),
            )
        b["teacher_weight"] = teacher_weight(plan, step, b.get("optical_pair", False), b["domain"])
        return b

    def extra(z, b, stages=None):
        value = supervised_extra(z, b, plan, stages)
        factor = b["teacher_weight"]
        dual = quality is not None and b["domain"] == "repeat"
        if student and (factor or dual):
            with torch.no_grad():
                target = predict(teacher, b, b.get("optical_pair", False))
            if dual:
                value = value + plan["dual_weight"] * dual_risk(
                    z, b, quality_prediction(quality, b), target
                )
            scale = 0.004 + 0.35 * b["shot"][:, None, None, None].sqrt()
            error = ((z - target) / scale)[..., 8:-8, 8:-8]
            value = value + factor * 0.12 * torch.log1p(error.square().mean((1, 2, 3))).mean()
            if selective:
                value = value + factor * plan["feature_weight"] * feature_risk(
                    student_features, teacher_features
                )
        elif selective:
            student_features.clear()
        return value

    optimize(
        model,
        recipe,
        meta,
        impl,
        plan["steps"] if until is None else until,
        make_batch,
        lambda m, b: with_mosaic_loss(
            m,
            b,
            plan.get("mosaic_weight"),
            lambda: loss(
                m,
                b,
                b.get("optical_pair", False),
                extra=extra,
                preclamp="edge_weight" in plan,
                paired_weight=plan.get("paired_weight", 0.20),
            ),
        ),
        pause_file=ROOT / "dec26/selective.pause" if selective else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "detail",
            "directional",
            "student",
            *read(DETAIL)["followups"],
            *read(DETAIL)["pilots"],
            *read(DETAIL)["reconstruction"],
            *read(DETAIL)["sensor_trials"],
            *read(DETAIL)["learned_trials"],
            *read(DETAIL)["capacity_trials"],
            *read(DETAIL)["refinement_trials"],
            *read(DETAIL)["conditional_trials"],
            *read(DETAIL)["recovery_trials"],
        ],
    )
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    with (ROOT / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(args.stage, args.until)
