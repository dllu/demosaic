"""Measure existing EMAs under the shared queue lock before the General28 trials."""

import gzip
import json
import math
import os
import statistics
import subprocess
import traceback
from collections import defaultdict
from pathlib import Path

import run_nafnet_detail as queue
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import copy_verified, publish
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from prepare_encoder30 import PROBE, prepare
from report_spectral_quality import compare_scores, read_endpoint
from run_native_bakeoff import run, verified_endpoint

from demosaic.naf_engine import narrow_directory
from demosaic.release_models import MODES

RESULTS = Path("docs/results")
OUT = RESULTS / "nafnet-refinement"


def intermediate(cfg, stage, step, teacher):
    plan = stage_plan(cfg, stage)
    ck = verified_endpoint(plan["run_name"], step)
    if ck is None:
        raise ValueError(f"Missing intermediate EMA for {stage} at {step}")
    receipt = read(ck.with_suffix(".json"))
    recipe = read(ck.parent / "recipe.json")
    if (
        receipt["complete"] is not False
        or receipt["recipe"] != digest(ck.parent / "recipe.json")
        or receipt["examples"] != step * plan["batch"]
        or recipe["parent_ema_sha256"] != digest(teacher)
        or any(recipe.get(k) != v for k, v in plan.items())
    ):
        raise ValueError(f"Intermediate recipe mismatch for {ck}")
    marker = queue.WORK / (queue.label(ck) + "-review.json")
    if not marker.exists():
        queue.wait_if_paused()
        queue.review(ck, teacher, step)
    review = read(marker)
    if review["checkpoint"] != receipt["sha256"] or not Path(review["report"]).is_file():
        raise ValueError(f"Wrong review marker for {ck}")
    return ck


def paired_curve(checkpoints, output):
    """Pair all updates by photograph and camera scene, including ordinary noise alone."""
    quality = read(RESULTS / "full-corpus-long100k-primary-v1/primary.json")
    baseline = inputs = None
    rows = {}
    for ck in checkpoints:
        name = queue.label(ck)
        scores, conditions, primary = read_endpoint(RESULTS, name, quality)
        if (
            primary["checkpoint"]["sha256"] != digest(ck)
            or primary["checkpoint"]["weights"] != "EMA"
        ):
            raise ValueError("Mismatched PSNR checkpoint")
        data = defaultdict(list)
        keys = set()
        with gzip.open(RESULTS / name / "primary-rows.jsonl.gz", "rt") as stream:
            for row in map(json.loads, stream):
                keys.add((row["stage"], row["id"], row["input_sha256"]))
                if row["stage"] == "photo" and row["condition"] not in ("adc-only", "highlights"):
                    data[row["id"]].append(row["metrics"]["srgb_psnr"])
        if len(data) != 427 or any(len(v) != 20 for v in data.values()):
            raise ValueError("Incomplete ordinary-noise observations")
        scores["ordinary"] = {k: statistics.mean(v) for k, v in data.items()}
        if baseline is None:
            baseline, inputs = scores, keys
        if inputs != keys:
            raise ValueError("Mismatched panel observations")
        rows[name] = {
            "checkpoint": digest(ck),
            "observations_sha256": primary["observations_sha256"],
            "means": {k: statistics.mean(v.values()) for k, v in scores.items()},
            "photo_conditions": conditions,
            "vs_control": {k: compare_scores(v, baseline[k]) for k, v in scores.items()},
        }
    publish(output, {"control": queue.label(checkpoints[0]), "rows": rows})


def gain_sweep(ck):
    sha = digest(ck)
    out = OUT / ck.stem / "gain"
    rows = {}
    control = read(RESULTS / queue.label(ck) / "calibrated-plaque.json")
    for gain in (1.0, 0.75, 0.5, 0.0):
        queue.wait_if_paused()
        queue.status("checking calibrated stars", checkpoint=ck.name, gain=gain)
        directory = out / f"{gain:g}"
        path = directory / "calibrated-plaque.json"
        if not path.exists():
            run(
                [
                    "scripts/replay_native_backbone_plaque.py",
                    ck,
                    directory,
                    "--directional-gain",
                    gain,
                ],
                queue.WORK / "refinement-gain.log",
            )
        r = read(path)
        if (
            r["directional_gain"] != gain
            or r["checkpoint"] != sha
            or r["linear_sha256"] != digest(directory / "calibrated-plaque-linear.npy")
            or any(
                r[k] != control[k]
                for k in (
                    "checkpoint",
                    "fixed_prior_receipt",
                    "sensor_xywh",
                    "noise",
                    "source_sha256",
                    "supplied_radial_field",
                    "supplied_sigma_rgb_px",
                    "policy",
                    "raw_display_ev",
                )
            )
            or len(r["linear_edges"]) != 5
        ):
            raise ValueError("Unmatched gain sweep")
        peaks = {
            row: max(rgb[1] for edge in edges for rgb in edge["undershoot_overshoot_reversal"])
            for row, edges in r["linear_edges"].items()
        }
        rows[str(gain)] = {
            "receipt": digest(path),
            "width_px": r["width_px"],
            "midpoint_spread_px": r["midpoint_spread_px"],
            "bright_overshoot_by_row": peaks,
            "worst": max(peaks.values()),
            "same_linear_as_original": r["linear_sha256"] == control["linear_sha256"],
        }
    publish(out / "summary.json", {"checkpoint": sha, "gains": rows})


def geometry(ck, size, deep_fp8=False):
    sha = digest(ck)
    flags = ["--deep-fp8"] if deep_fp8 else []
    suffix = "-e4m3" if deep_fp8 else ""
    directory = ROOT / "trt" / sha / narrow_directory(size, deep_fp8=deep_fp8)
    evidence = directory / "benchmark.json"
    out = OUT / ck.stem / f"tile-{size}{suffix}"
    out.mkdir(exist_ok=True, parents=True)
    log = out / "export.log"
    queue.wait_if_paused()
    queue.status(
        "checking tile geometry", checkpoint=ck.name, tile=size, overlap=32, deep_fp8=deep_fp8
    )
    engine = out / "engine.json"
    if not evidence.exists() and not engine.exists():
        deps = os.pathsep.join(str(queue.WORK / p) for p in ("onnx-deps", "onnx-libs"))
        run(
            [
                "scripts/benchmark_native_engine.py",
                "nafnet",
                engine,
                "--checkpoint",
                ck,
                "--size",
                size,
                "--export-missing",
                "--single-pass",
                "--narrow-overlap",
                *flags,
            ],
            log,
            extra_pythonpath=deps,
        )
    copy_verified(evidence, engine, digest(evidence))
    binding = read(engine)
    if (binding["checkpoint_sha256"], binding["size"], binding["overlap"]) != (sha, size, 32):
        raise ValueError("Tile timing has the wrong engine")
    if ("deep_fp8" in binding) != deep_fp8:
        raise ValueError("Wrong precision in engine receipt")
    if deep_fp8:
        record = binding["deep_fp8"]
        if not record["fp8_compute"] or record["inspector_sha256"] != digest(
            engine.with_suffix(".inspector.json")
        ):
            raise ValueError("Unverified FP8 compute tactics")
    queue.time_optical_graph(ck, sha, replay_dir=out, size=size, engine=engine, deep_fp8=deep_fp8)
    queue.wait_if_paused()
    context = out / "context.json"
    if not context.exists():
        run(["scripts/audit_native_context.py", ck, context, "--local-size", size, *flags], log)
    audit = read(context)
    if audit["checkpoint"] != sha or audit["rows"]["local32"]["engine"] != digest(engine):
        raise ValueError("Context audit used a different engine")
    name = f"{queue.label(ck)}-trt{size}x32{suffix}"
    receipt = Path(".cache/fixed-qualitative/runs") / name / "receipt.json"
    queue.wait_if_paused()
    if not receipt.is_file():
        run(
            [
                "scripts/fixed_qualitative.py",
                "render",
                "--mode",
                "unified",
                "--ca-prior",
                "auto",
                "--checkpoint",
                ck,
                "--label",
                name,
                "--unified-engine-dir",
                directory,
                *flags,
            ],
            log,
        )
    fixed = read(receipt)
    if (
        fixed["checkpoint_sha256"] != sha
        or fixed["unified_neural_engine"]["sha256"] != digest(engine)
        or fixed.get("research_fp8", False) != deep_fp8
        or len(fixed["cases"]) != 37
    ):
        raise ValueError("Unmatched deployment crops")
    copy_verified(receipt, out / "fixed-run.json", digest(receipt))
    deployment_detail(name, out, fixed, log)
    if size != 384 or deep_fp8:
        control_size = size if deep_fp8 else 384
        baseline = f"{queue.label(ck)}-trt{control_size}x32"
        path = out / ("vs-fp16.json" if deep_fp8 else "vs-384.json")
        grid = [] if deep_fp8 else ["--compare-grids"]
        if not path.is_file():
            run(
                ["scripts/compare_spectral_engines.py", baseline, name, path, *grid],
                log,
                gpu_required=False,
            )
        delta = read(path)
        if delta["eager_receipt_sha256"] != digest(
            out.parent / f"tile-{control_size}/fixed-run.json"
        ) or delta["compiled_receipt_sha256"] != digest(receipt):
            raise ValueError("Grid comparison has different fixed receipts")


def deployment_detail(name, out, fixed, log):
    """Bind star profiles and both registered mesh contrasts to the actual timed engine's crops."""
    mesh = out / "cab-contrast.json"
    if not mesh.exists():
        run(
            ["scripts/score_cab_contrast.py", "--run", name, "--spatial-checks", "--output", mesh],
            log,
            gpu_required=False,
        )
    cases = read(mesh)["cases"]
    if len(cases) != 4 or any(
        row["models"][name]["sensor_sha256"] != fixed["cases"][key]["sensor_chw_sha256"]
        for key, row in cases.items()
    ):
        raise ValueError("Mismatched deployment meshes")
    plaque = out / "plaque-profiles.json"
    if not plaque.exists():
        run(
            [
                "scripts/report_unified_plaque.py",
                name,
                out,
                "--display-profiles",
                "--candidate-label",
                name,
            ],
            log,
            gpu_required=False,
        )
    if (
        read(plaque)["bindings"][name]["output"]
        != fixed["cases"]["plaque/plaque-fit/celebration"]["sensor_chw_sha256"]
    ):
        raise ValueError("Mismatched deployment plaque")


def control_bins(ck):
    """Do not modify a completed repeat panel. Verify the replay against its inputs."""
    queue.wait_if_paused()
    queue.status("checking repeat errors by brightness and texture", checkpoint=ck.name)
    out = OUT / ck.stem
    out.mkdir(exist_ok=True, parents=True)
    control = RESULTS / queue.label(ck) / "confirm-snr.json"
    bins = out / "repeat-bins.json"
    replay = out / "confirm-snr.json"
    if not bins.exists():
        run(
            [
                "scripts/confirm_spectral_snr.py",
                "evaluate",
                "docs/results/spectral-ca-boundary-v1/confirm-snr-plan.json",
                ".cache/spectral-boundary-v1/confirm-snr.npz",
                ck,
                replay,
                "--quality-reference",
                control,
                "--repeat-bins",
                bins,
            ],
            queue.WORK / "refinement-repeat.log",
        )
    if (
        read(bins)["checkpoint_sha256"] != digest(ck)
        or read(bins)["canonical_sha256"] != digest(replay)
        or read(replay)["quality_reference_sha256"] != digest(control)
    ):
        raise ValueError("Wrong repeat reference")


def optional(pending, probe, *args):
    """Retain failed inference checks without blocking the next independent job."""
    try:
        return probe(*args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as e:
        pending.append(f"{probe.__name__} {e}")
        publish(queue.WORK / "refinement-timings-pending.json", {"checkpoints": pending})
        traceback.print_exc()
        return None


def pool_replay(ck):
    """Evaluate the same Pairs28 EMA with wider local pooling on all fixed observations."""
    queue.wait_if_paused()
    queue.status("checking 128/32 pooling", checkpoint=ck.name)
    base = queue.label(ck)
    label = base + "-pool128"
    out = OUT / ck.stem / "pool128"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "pool.log"
    receipt = Path(".cache/fixed-qualitative/runs") / label / "receipt.json"
    if not receipt.is_file():
        run(
            [
                "scripts/fixed_qualitative.py",
                "render",
                "--mode",
                "unified",
                "--ca-prior",
                "auto",
                "--checkpoint",
                ck,
                "--label",
                label,
                "--pool128",
            ],
            log,
        )
    fixed = read(receipt)
    sha = digest(ck)
    if (
        fixed["checkpoint_sha256"] != sha
        or fixed["pooling"] != [128, 32]
        or len(fixed["cases"]) != 37
    ):
        raise ValueError("Wrong Pairs28 replay")
    copy_verified(receipt, out / "fixed-run.json", digest(receipt))
    diff = out / "vs-96.json"
    if not diff.exists():
        run(["scripts/compare_spectral_engines.py", base, label, diff], log, gpu_required=False)
    delta = read(diff)
    if delta["eager_receipt_sha256"] != digest(RESULTS / base / "fixed-run.json") or delta[
        "compiled_receipt_sha256"
    ] != digest(receipt):
        raise ValueError("Mismatched pooling controls")
    contrast = out / "cab-contrast.json"
    if not contrast.exists():
        run(
            [
                "scripts/score_cab_contrast.py",
                "--run",
                base,
                "--run",
                label,
                "--spatial-checks",
                "--output",
                contrast,
            ],
            log,
            gpu_required=False,
        )
    cases = read(contrast)["cases"]
    if len(cases) != 4 or any(
        case["models"][k]["checkpoint"] != sha for case in cases.values() for k in (base, label)
    ):
        raise ValueError("Incomplete cab replay")


def speed_decision(probe, sha, *, include_fp8=False):
    """Require a single layout to meet both CLI budgets, including startup and I/O."""
    registry = read(Path("configs/fixed-qualitative.json"))
    layouts = {}
    keys = ["384", "416", "448"]
    if include_fp8:
        keys.append("384-e4m3")
    for key in keys:
        size = int(key.split("-")[0])
        out = OUT / probe.stem / f"tile-{key}"
        engine = out / "engine.json"
        paths = {s: out / f"{s}-graph.json" for s in ("cab", "platform")}
        if not all(p.is_file() for p in (engine, *paths.values())):
            continue
        binding = read(engine)
        if (binding["checkpoint_sha256"], binding["size"], binding["overlap"]) != (sha, size, 32):
            raise ValueError("Unmatched Encoder30 benchmark")
        if ("deep_fp8" in binding) != key.endswith("-e4m3"):
            raise ValueError("Unexpected timing precision")
        times = {}
        for scene, path in paths.items():
            r = read(path)
            rows = [e for e in r["exports"] if e["mode"] == "unified"]
            src = registry["sources"][registry["scenes"][scene]["input"]]
            if (
                r["checkpoint"] != sha
                or r["scene"] != scene
                or r["source_sha256"] != src["sha256"]
                or r["benchmark_sha256"] != digest(engine)
                or r["status"] != "completed paired full-frame exports"
                or len(rows) != 2
                or len({e["tiff_sha256"] for e in rows}) != 1
                or any(
                    e["receipt"]["cuda_tile_graphs"] != 1
                    or e["checkpoint"] != sha
                    or not 0 < e["wall_seconds"] < math.inf
                    for e in rows
                )
            ):
                raise ValueError("Invalid full-frame Encoder30 timing")
            times[scene] = statistics.mean(e["wall_seconds"] for e in rows)
        layouts[key] = {
            "seconds": times,
            "receipts": {s: digest(p) for s, p in paths.items()},
        }
    eligible = [k for k, r in layouts.items() if max(r["seconds"].values()) <= 30]
    return {
        "run": bool(eligible),
        "probe_sha256": sha,
        "layouts": layouts,
        "eligible": eligible,
        "rule": "Mean of two graph CLI exports at most 30 s on both RAWs at the same layout",
    }


def flat_decision(noise):
    """Compare Noise28 to the paired Quality draws on all 96 known smooth surfaces."""
    path = RESULTS / queue.label(noise) / "flat-nulls.json"
    data = read(path)
    if (
        data["checkpoints"] != {"Quality": MODES["quality"].sha256, noise.stem: digest(noise)}
        or data["source_sha256"] != digest("scripts/audit_spectral_nulls.py")
        or data["precision"] != "CUDA IEEE FP32"
        or data["draws_per_surface"] != 2
        or data["count"] != 96
        or len(data["rows"]) != 96
    ):
        raise ValueError("Unmatched flat-field measurements")
    values = {}
    for model in ("Quality", noise.stem):
        means = {}
        for channel in ("green", "chroma"):
            key = channel + "_highpass_rms_dn16"
            value = data["summary"][model]["all"][key]["mean"]
            if not 0 <= value < math.inf or not math.isclose(
                value, statistics.mean(row["models"][model][key] for row in data["rows"])
            ):
                raise ValueError("Wrong high-pass mean")
            means[channel] = value
        values[model] = means
    return {
        "run": any(v > values["Quality"][k] for k, v in values[noise.stem].items()),
        "means_dn16": values,
        "receipt": digest(path),
        "rule": "Noise28 exceeds Quality in either green or chroma high-pass RMS",
    }


def replay_trained(ck, speed, pending):
    """Check the largest source of timing uncertainty again on the actual EMA."""
    for size in (384, 416, 448):
        if size == 384 or str(size) in speed["eligible"]:
            optional(pending, geometry, ck, size)


def diagnostics(cfg, teacher, pending):
    OUT.mkdir(parents=True, exist_ok=True)
    endpoints = {}
    for stage in ("general28", "gentle28"):
        plan = stage_plan(cfg, stage)
        endpoints[stage] = parent_endpoint(ROOT / plan["run_name"], plan["steps"])[0]
    for ck, size in ((endpoints["general28"], 448), (teacher, 416)):
        for tile in (384, size):
            optional(pending, geometry, ck, tile)
    for size in (384, 416):
        optional(pending, geometry, teacher, size, True)
    queue.wait_if_paused()
    queue.status("checking full encoder initialization")
    initialized = optional(pending, prepare, cfg, PROBE)
    speed = None
    if initialized:
        ck, sha = initialized
        for size in (384, 416, 448):
            optional(pending, geometry, ck, size)
        speed = optional(pending, speed_decision, ck, sha)
    if speed is None or not speed["layouts"]:
        speed = {"run": False, "pending": "No verified pairs of timing receipts"}
    publish(OUT / "encoder30-decision.json", speed)

    for stage, final in endpoints.items():
        early = [intermediate(cfg, stage, step, teacher) for step in (6000, 9000)]
        paired_curve([final, *early], OUT / f"{stage}-curve.json")
        control_bins(final)
    paired_curve(list(endpoints.values()), OUT / "gentle28-vs-general28.json")
    for ck in (endpoints["general28"], teacher):
        optional(pending, gain_sweep, ck)
    return speed
