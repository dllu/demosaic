"""Measure existing EMAs under the shared queue lock before the General28 trials."""

import gzip
import json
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
from report_spectral_quality import compare_scores, read_endpoint
from run_native_bakeoff import run, verified_endpoint

from demosaic.naf_engine import narrow_directory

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


def geometry(ck, size):
    sha = digest(ck)
    directory = ROOT / "trt" / sha / narrow_directory(size)
    evidence = directory / "benchmark.json"
    out = OUT / ck.stem / f"tile-{size}"
    out.mkdir(exist_ok=True, parents=True)
    log = out / "export.log"
    queue.wait_if_paused()
    queue.status("checking tile geometry", checkpoint=ck.name, tile=size, overlap=32)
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
            ],
            log,
            extra_pythonpath=deps,
        )
    copy_verified(evidence, engine, digest(evidence))
    binding = read(engine)
    if (binding["checkpoint_sha256"], binding["size"], binding["overlap"]) != (sha, size, 32):
        raise ValueError("Tile timing has the wrong engine")
    queue.time_optical_graph(ck, sha, replay_dir=out, size=size, engine=engine)
    queue.wait_if_paused()
    context = out / "context.json"
    if not context.exists():
        run(["scripts/audit_native_context.py", ck, context, "--local-size", size], log)
    audit = read(context)
    if audit["checkpoint"] != sha or audit["rows"]["local32"]["engine"] != digest(engine):
        raise ValueError("Context audit used a different engine")
    name = f"{queue.label(ck)}-trt{size}x32"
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
            ],
            log,
        )
    fixed = read(receipt)
    if (
        fixed["checkpoint_sha256"] != sha
        or fixed["unified_neural_engine"]["sha256"] != digest(engine)
        or len(fixed["cases"]) != 37
    ):
        raise ValueError("Unmatched deployment crops")
    copy_verified(receipt, out / "fixed-run.json", digest(receipt))
    if size != 384:
        baseline = queue.label(ck) + "-trt384x32"
        path = out / "vs-384.json"
        if not path.is_file():
            run(
                ["scripts/compare_spectral_engines.py", baseline, name, path, "--compare-grids"],
                log,
                gpu_required=False,
            )
        delta = read(path)
        if delta["eager_receipt_sha256"] != digest(out.parent / "tile-384/fixed-run.json") or delta[
            "compiled_receipt_sha256"
        ] != digest(receipt):
            raise ValueError("Grid comparison has different fixed receipts")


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


def diagnostics(cfg, teacher, pending):
    OUT.mkdir(parents=True, exist_ok=True)
    endpoints = {}
    for stage in ("general28", "gentle28"):
        plan = stage_plan(cfg, stage)
        final = parent_endpoint(ROOT / plan["run_name"], plan["steps"])[0]
        endpoints[stage] = final
        early = [intermediate(cfg, stage, step, teacher) for step in (6000, 9000)]
        paired_curve([final, *early], OUT / f"{stage}-curve.json")
        control_bins(final)

    # These inference-only diagnostics may fail independently of training.
    for ck, size in ((endpoints["general28"], 448), (teacher, 416)):
        for probe, args in ((gain_sweep, ()), (geometry, (384,)), (geometry, (size,))):
            try:
                probe(ck, *args)
            except (
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                subprocess.CalledProcessError,
            ) as e:
                pending.append(f"{ck.stem} {probe.__name__}{args} {e}")
                publish(queue.WORK / "refinement-timings-pending.json", {"checkpoints": pending})
                traceback.print_exc()
