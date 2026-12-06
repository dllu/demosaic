"""Run matched 80k backbone schedules and their reviews serially on the local GB10."""

import fcntl
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from benchmark_sensor_backbones import ROOT, digest

from demosaic.unified_backbone import DONORS


def run(argv, log, *, gpu_required=True):
    with log.open("a", buffering=1) as stream, (ROOT / "training.lock").open("a") as gpu:
        if gpu_required and argv[0] != "scripts/train_native_backbone.py":
            fcntl.flock(gpu, fcntl.LOCK_EX)
        print(datetime.now(UTC).isoformat(), argv, file=stream)
        subprocess.run(
            [sys.executable, "-u", *map(str, argv)],
            check=True,
            env={**os.environ, "PYTHONPATH": "src:scripts"},
            stdout=stream,
            stderr=subprocess.STDOUT,
        )


def verified_endpoint(family, step):
    out = ROOT / family
    stem = f"{family}-{step:06d}"
    path = out / (stem + ".safetensors")
    receipt = out / (stem + ".json")
    if not path.exists() or not receipt.exists():
        return None
    binding = json.loads(receipt.read_text())
    if binding["step"] != step or digest(path) != binding["sha256"]:
        raise ValueError(f"Damaged checkpoint {path}")
    return path


def evaluate_panel(family, step, ck):
    label = f"native-{family}-{step:06d}"
    out = Path("docs/results") / label
    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / family / "evaluation" / str(step)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "evaluation.log"
    source = ck.with_suffix(".json")
    receipt = json.loads(source.read_text())
    recipe = ck.parent / "recipe.json"
    if receipt["sha256"] != digest(ck) or receipt["recipe"] != digest(recipe):
        raise ValueError("Training receipt mismatch")
    record = {
        **receipt,
        "archive": str(ck.resolve()),
        "checkpoint_sha256": receipt["sha256"],
        "training_recipe": json.loads(recipe.read_text()),
        "training_log_sha256_at_review": digest(ck.parent / "updates.jsonl"),
        "weights": "EMA",
        "inference_policy": {
            "primary": "CUDA IEEE FP32",
            "fixed": "FP16, 512/128, batch 2, auto CA prior",
        },
        "reference_checkpoint": "037b600b2847bffae3ef5df0df3bc12f2a4eb6b3d67ddc0a246b2f5873c6ba4b",
    }
    (out / "checkpoint.json").write_text(json.dumps(record, indent=2) + "\n")
    if not (out / "primary.json").is_file():
        run(
            [
                "scripts/evaluate_direct_ca.py",
                "primary",
                ck,
                out,
                "--unified",
                "--step",
                step,
                "--primary-cache",
                work / "primary-cache",
            ],
            log,
        )
    if not (out / "paired-primary.json").is_file():
        run(
            [
                "scripts/report_spectral_quality.py",
                out / "paired-primary.json",
                "circular-pupil-576",
                label,
                "--independent-donor",
                DONORS[family],
            ],
            log,
        )
    if not (out / "pixelshift.json").is_file():
        run(
            [
                "scripts/evaluate_pixelshift.py",
                ".cache/unified-v10/data/pixelshift/test",
                out / "pixelshift.json",
                "--checkpoint",
                ck,
            ],
            log,
        )
    if not (out / "target-domains.json").is_file():
        run(
            [
                "scripts/confirm_spectral_snr.py",
                "evaluate",
                "docs/results/spectral-ca-boundary-v1/confirm-snr-plan.json",
                ".cache/spectral-boundary-v1/confirm-snr.npz",
                ck,
                out / "confirm-snr.json",
                "--quality-reference",
                "docs/results/spectral-ca-boundary-v1/confirm-snr.json",
                "--target-domains",
                out / "target-domains.json",
            ],
            log,
        )
    native = Path(".cache/fixed-qualitative/runs") / label / "receipt.json"
    if not native.exists():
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
            ],
            log,
        )
    if json.loads(native.read_text())["checkpoint_sha256"] != digest(ck):
        raise ValueError("Native review checkpoint mismatch")
    if not (out / "fixed.json").exists():
        run(
            [
                "scripts/report_ca_fixed.py",
                "--fast",
                "plaque-v1-fast",
                "--quality",
                "plaque-v1-quality",
                "--joint",
                "ca-corpus-v1-optical-verified",
                "--direct",
                "direct-ca-v1-release",
                "--previous-spectral",
                "circular-pupil-576",
                "--reference-label",
                "Circular pupil",
                "--spectral",
                label,
                "--candidate-label",
                label,
                "--output",
                out,
            ],
            log,
        )
    if not (out / "cab-contrast.json").exists():
        run(
            [
                "scripts/score_cab_contrast.py",
                "--spatial-checks",
                "--run",
                "plaque-v1-quality",
                "--run",
                "direct-ca-v1-release",
                "--run",
                "circular-pupil-576",
                "--run",
                label,
                "--output",
                out / "cab-contrast.json",
            ],
            log,
        )
    if not (out / "cab-color.json").exists():
        run(
            ["scripts/audit_cab_color.py", out / "cab-color.json", "circular-pupil-576", label], log
        )
    if not (out / "native-checks.json").exists():
        run(
            [
                "scripts/report_spectral_cab.py",
                "--run",
                label,
                "--output",
                out,
                "--candidate-label",
                label,
            ],
            log,
        )
    if not (out / "plaque-profiles.json").exists():
        run(["scripts/report_unified_plaque.py", label, out, "--display-profiles"], log)
    if not (out / "calibrated-plaque.json").exists():
        run(["scripts/replay_native_backbone_plaque.py", ck, out], log)
    if not (out / "flat-nulls.json").exists():
        run(["scripts/audit_spectral_nulls.py", out / "flat-nulls.json", ck], log)
    for junction, file in ((False, "boundary-leakage.json"), (True, "crossing-leakage.json")):
        if not (out / file).exists():
            run(
                [
                    "scripts/audit_spectral_leakage.py",
                    out / file,
                    ck,
                    "--coupled",
                    *(["--junction"] if junction else []),
                ],
                log,
            )
    if not (out / "optical.json").exists():
        run(["scripts/evaluate_direct_ca.py", "optical", ck, out, "--unified", "--step", step], log)


def benchmark(family):
    directory = Path("docs/results/v11-backbone-gate0")
    measurement = directory / f"{family}-bounded.json"
    if not measurement.exists() or not any(
        r.get("effective_batch") == 32 for r in json.loads(measurement.read_text())["measurements"]
    ):
        run(
            ["scripts/benchmark_sensor_backbones.py", family, measurement],
            ROOT / f"gate0-{family}.log",
        )
    engine = directory / f"{family}-engine.json"
    if (ROOT / "trt" / f"{family}-384.onnx").is_file() and not engine.is_file():
        run(["scripts/benchmark_native_engine.py", family, engine], ROOT / f"engine-{family}.log")


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Let a manually started initial segment checkpoint before taking ownership.
    with (ROOT / "training.lock").open("a") as initial:
        fcntl.flock(initial, fcntl.LOCK_EX)
    families = ("xrestormer", "nafnet", "nafx")
    failures = []
    steps = [50, 150, 500, *range(2000, 80001, 2000)]
    for step in steps:
        for family in families:
            if step == 500:
                try:
                    benchmark(family)
                except subprocess.CalledProcessError as err:
                    print("Deployment benchmark needs attention", family, err, flush=True)
            ck = verified_endpoint(family, step)
            if ck is None:
                run(
                    ["scripts/train_native_backbone.py", family, "--until", step],
                    ROOT / f"train-{family}.log",
                )
                ck = verified_endpoint(family, step)
                if ck is None:
                    raise RuntimeError(f"Training paused before {family} step {step}")
            out = ROOT / family / f"preview-{step:06d}.json"
            print(datetime.now(UTC).isoformat(), family, step, ck, flush=True)
            try:
                if not out.exists():
                    run(
                        ["scripts/preview_native_backbone.py", ck, out],
                        ROOT / family / "preview.log",
                    )
                if json.loads(out.read_text())["checkpoint"]["loaded_sha256"] != digest(ck):
                    raise ValueError(f"Preview binding mismatch {out}")
                run(
                    [
                        "scripts/report_native_learning_curves.py",
                        "docs/results/v11-backbone-gate0/development.json",
                    ],
                    ROOT / "learning-curves.log",
                    gpu_required=False,
                )
                previews = Path("docs/results/v11-backbone-gate0")
                if (
                    family == families[-1]
                    and not (previews / f"photo-crops-with-nafx-{step:06d}.json").exists()
                ):
                    run(
                        [
                            "scripts/review_native_learning_crops.py",
                            step,
                            previews,
                            "--include-nafx",
                        ],
                        ROOT / "learning-curves.log",
                        gpu_required=False,
                    )
                if step in (10000, 80000):
                    evaluate_panel(family, step, ck)
                if step in (150, 2000):
                    panel = previews / f"{family}-{step:06d}"
                    if not (panel / "calibrated-plaque.json").is_file():
                        run(
                            ["scripts/replay_native_backbone_plaque.py", ck, panel],
                            ROOT / "plaque.log",
                        )
            except (ValueError, subprocess.CalledProcessError) as err:
                # Preserve the failed review and let the other architecture train.
                failures.append((family, step, str(err)))
                (ROOT / "pending-reviews.json").write_text(json.dumps(failures, indent=2) + "\n")
    if failures:
        raise RuntimeError(f"Review(s) need attention: {failures}")


if __name__ == "__main__":
    main()
