"""Share one GB10 between independent native learners using bounded wall-time slices."""

import fcntl
import itertools
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from benchmark_sensor_backbones import CALIBRATION, ROOT, digest
from bind_native_backbone_endpoint import bind, copy_verified, publish

from demosaic.unified_backbone import DONORS


def wait_for_optimizer(process, directory, started, *, timeout=300, poll=15, grace=15):
    """Give an interrupted atomic save time to finish, then retain the last complete optimizer."""
    partial = directory / "resume.pt.tmp"
    while True:
        try:
            code = process.wait(timeout=poll)
        except subprocess.TimeoutExpired:
            try:
                info = partial.stat()
            except FileNotFoundError:
                continue
            idle = time.time() - info.st_mtime
            if info.st_mtime < started or idle < timeout or not (directory / "resume.pt").is_file():
                continue
            # A learner can wait on another learner's GPU lock during startup.
            # Only interrupt a writer holding this particular file descriptor.
            fds = Path(f"/proc/{process.pid}/fd")
            if not any(fd.resolve(strict=False) == partial.resolve() for fd in fds.glob("*")):
                continue
            process.terminate()
            try:
                code = process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    now = partial.stat()
                except FileNotFoundError:
                    continue
                if not os.path.samestat(info, now) or (now.st_mtime_ns, now.st_size) != (
                    info.st_mtime_ns,
                    info.st_size,
                ):
                    continue
                process.kill()
                code = process.wait()
            if code:
                try:
                    partial.rename(directory / f"stalled-{info.st_mtime_ns}.pt.partial")
                except FileNotFoundError:
                    pass
                # Exclude waiting for the GPU and updates already charged to a durable save.
                segment = directory / "segments.jsonl"
                last_committed = (directory / "resume.pt").stat().st_mtime
                charge_from = max(
                    started,
                    last_committed,
                    segment.stat().st_mtime if segment.exists() else started,
                )
                finished = time.time()
                return {
                    "run": directory.name,
                    "partial_bytes": info.st_size,
                    "idle_seconds": idle,
                    "wall_seconds": finished - started,
                    "uncommitted_seconds": max(0.0, finished - charge_from),
                }
        if code:
            raise subprocess.CalledProcessError(code, process.args)
        return None


def run(argv, log, *, gpu_required=True, extra_pythonpath=None):
    with log.open("a", buffering=1) as stream, (ROOT / "training.lock").open("a") as gpu:
        if gpu_required and argv[0] != "scripts/train_native_backbone.py":
            fcntl.flock(gpu, fcntl.LOCK_EX)
        print(datetime.now(UTC).isoformat(), argv, file=stream)
        command = [sys.executable, "-u", *map(str, argv)]
        env = {
            **os.environ,
            "PYTHONPATH": "src:scripts"
            + (os.pathsep + str(extra_pythonpath) if extra_pythonpath else ""),
        }
        if argv[0] == "scripts/train_native_backbone.py":
            directory = ROOT / argv[argv.index("--run-name") + 1]
            started = time.time()
            with subprocess.Popen(
                command, env=env, stdout=stream, stderr=subprocess.STDOUT
            ) as child:
                return wait_for_optimizer(child, directory, started)
        subprocess.run(command, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)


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


def evaluate_panel(family, step, ck, *, matched_parent=None, repeat_bins=False):
    label = f"native-{family}-{step:06d}"
    out = Path("docs/results") / label
    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / family / "evaluation" / str(step)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "evaluation.log"
    budget = RUNS[family][2] if family in RUNS else None
    publish(out / "checkpoint.json", bind(ck, out, label, update_budget=budget))
    reference = matched_parent or "circular-pupil-576"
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
                reference,
                label,
                *([] if matched_parent else [
                    "--independent-donor",
                    DONORS[json.loads((ck.parent / "recipe.json").read_text())["family"]],
                ]),
            ],
            log,
            gpu_required=False,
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
                "--target-domains",
                out / "target-domains.json",
                *(["--repeat-bins", out / "repeat-bins.json"] if repeat_bins else []),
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
    native_record = json.loads(native.read_text())
    if native_record["checkpoint_sha256"] != digest(ck) or len(native_record["cases"]) != 37:
        raise ValueError("Native review checkpoint mismatch")
    copy_verified(native, out / "fixed-run.json", digest(native))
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
                reference,
                "--reference-label",
                "Matched parent" if matched_parent else "Circular pupil",
                "--spectral",
                label,
                "--candidate-label",
                label,
                "--output",
                out,
            ],
            log,
            gpu_required=False,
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
            gpu_required=False,
        )
    if not (out / "cab-color.json").exists():
        run(
            ["scripts/audit_cab_color.py", out / "cab-color.json", "circular-pupil-576", label],
            log,
            gpu_required=False,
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
                "--contrast",
                out / "cab-contrast.json",
            ],
            log,
            gpu_required=False,
        )
    # The embedded-prior profile board has the same basename as the fixed gallery board.
    embedded = out / "embedded-plaque"
    if not (embedded / "plaque-profiles.json").exists():
        run(
            [
                "scripts/report_unified_plaque.py",
                label,
                embedded,
                "--display-profiles",
                "--candidate-label",
                label,
            ],
            log,
            gpu_required=False,
        )
    calibrated = PREVIEWS / f"{family}-{step:06d}" if step == 2000 else out
    plaque_receipt = calibrated / "calibrated-plaque.json"
    if not plaque_receipt.exists():
        run(["scripts/replay_native_backbone_plaque.py", ck, calibrated], log)
    if json.loads(plaque_receipt.read_text())["checkpoint"] != digest(ck):
        raise ValueError(f"Calibrated plaque belongs to a different checkpoint: {plaque_receipt}")
    if not (out / "flat-nulls.json").exists():
        run(["scripts/audit_spectral_nulls.py", out / "flat-nulls.json", ck], log)
    if not (out / "real-sky-transfer.json").exists():
        run(
            [
                "scripts/audit_spectral_sky_transfers.py",
                out / "real-sky-transfer.json",
                "circular-pupil-576",
                label,
                "--checkpoint",
                CALIBRATION,
                "--checkpoint",
                ck,
            ],
            log,
        )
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


def benchmark_ema(family, step, ck, directory):
    result = directory / f"{family}-{step:06d}-engine-1024.json"
    log = ROOT / f"trained-engine-{step:06d}.log"
    engine_binding = ROOT / "trt" / digest(ck) / "benchmark.json"
    architecture = json.loads((ck.parent / "recipe.json").read_text())["family"]
    if not result.exists() or not engine_binding.exists():
        local_onnx = Path(".cache/unified-v10/onnx-py")
        run(
            [
                "scripts/benchmark_native_engine.py",
                architecture,
                result,
                "--checkpoint",
                ck,
                "--size",
                1024,
                "--export-missing",
            ],
            log,
            extra_pythonpath=local_onnx if local_onnx.is_dir() else None,
        )
    if digest(result) != digest(engine_binding):
        raise ValueError("Whole-tile benchmark differs from its local engine binding")
    timing = directory / f"{family}-{step:06d}-raw-timing.json"
    if not timing.exists():
        run(["scripts/time_native_raw_export.py", ck, timing], log)
    if json.loads(timing.read_text())["status"] == "completed paired full-frame exports":
        label = f"native-{family}-{step:06d}"
        review = directory / f"{family}-{step:06d}-deployment"
        review.mkdir(exist_ok=True)
        replays = {
            label: [],
            label + "-1024": ["--native-grid", 1024, 64],
            label + "-trt": ["--unified-engine-dir", engine_binding.parent],
        }
        for name, flags in replays.items():
            source = Path(".cache/fixed-qualitative/runs") / name / "receipt.json"
            if not source.exists():
                run(
                    [
                        "scripts/fixed_qualitative.py",
                        "render",
                        "--mode",
                        "unified",
                        "--checkpoint",
                        ck,
                        "--label",
                        name,
                        *flags,
                    ],
                    log,
                )
            record = json.loads(source.read_text())
            if record["checkpoint_sha256"] != digest(ck) or len(record["cases"]) != 37:
                raise ValueError(f"Wrong native deployment replay {name}")
            copy_verified(source, review / (name + ".json"), digest(source))
        for title, left, right, flags in (
            ("numerics", label + "-1024", label + "-trt", []),
            ("grid", label, label + "-1024", ["--compare-grids"]),
        ):
            path = review / (title + ".json")
            if not path.is_file():
                run(
                    ["scripts/compare_spectral_engines.py", left, right, path, *flags],
                    log,
                    gpu_required=False,
                )
        if not (review / "fixed.json").is_file():
            run(
                [
                    "scripts/report_ca_fixed.py",
                    "--output",
                    review,
                    "--quality",
                    "plaque-v1-quality",
                    "--compare",
                    "Circular-pupil",
                    "circular-pupil-576",
                    "--compare",
                    "Native eager",
                    label,
                    "--compare",
                    "Native TensorRT",
                    label + "-trt",
                ],
                log,
                gpu_required=False,
            )


def review_fences(families, step, directory):
    """Use both real train scenes to separate denoising from apparent mesh response."""
    from report_native_learning_curves import LEARNERS

    scenes = ["--scene", "cab", "--scene", "platform"]
    log = ROOT / "early-fences.log"
    runs = {"Quality": "plaque-v1-quality", "Circular-pupil": "circular-pupil-576"}
    for family in families:
        ck = verified_endpoint(family, step)
        label = f"native-{family}-fences-{step:06d}"
        receipt = Path(".cache/fixed-qualitative/runs") / label / "receipt.json"
        if not receipt.is_file():
            run(
                [
                    "scripts/fixed_qualitative.py",
                    "render",
                    "--mode",
                    "unified",
                    "--checkpoint",
                    ck,
                    "--label",
                    label,
                    *scenes,
                ],
                log,
            )
        data = json.loads(receipt.read_text())
        if data["checkpoint_sha256"] != digest(ck) or len(data["cases"]) != 8:
            raise ValueError(f"Incomplete Ochanomizu replay: {label}")
        runs[LEARNERS[family]] = label
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "fixed.json").exists():
        panels = [arg for name, label in runs.items() for arg in ("--compare", name, label)]
        run(
            ["scripts/report_ca_fixed.py", "--output", directory, *scenes, *panels],
            log,
            gpu_required=False,
        )
    if not (directory / "cab-contrast.json").exists():
        choices = [arg for label in runs.values() for arg in ("--run", label)]
        run(
            [
                "scripts/score_cab_contrast.py",
                "--spatial-checks",
                "--output",
                directory / "cab-contrast.json",
                *choices,
            ],
            log,
            gpu_required=False,
        )
    if not (directory / "sky-residuals.json").exists():
        run(
            [
                "scripts/measure_native_sky_residual.py",
                directory / "fixed.json",
                directory / "sky-residuals.json",
            ],
            log,
            gpu_required=False,
        )


# Full schedules continue independently. The extra-block and asinh controls have a
# 2k evaluation budget on the same 80k LR curve, so their comparisons are matched.
# Shares are relative active GPU seconds, independent of the speed of each update.
RUNS = {
    "nafx-warm": ("nafx", 4, 80000, ("--warm-start",)),
    "nafnet-warm": ("nafnet", 3, 80000, ("--warm-start",)),
    "nafx-two": ("nafx", 2, 2000, ("--warm-start", "--shallow-blocks", "2")),
    "nafnet-asinh": ("nafnet", 2, 2000, ("--warm-start", "--naf-tail", "asinh")),
    "xrestormer-warm": ("xrestormer", 1, 80000, ("--warm-start",)),
    "nafx": ("nafx", 2, 80000, ()),
    "nafnet": ("nafnet", 2, 80000, ()),
    "xrestormer": ("xrestormer", 1, 80000, ()),
}
CHECKS = (50, 150, 500, *range(2000, 80001, 2000))
PREVIEWS = Path("docs/results/v11-backbone-gate0")
PAIRED_PILOTS = {
    "hybrid-depth": ("nafx-warm", "nafx-two"),
    "naf-range": ("nafnet-warm", "nafnet-asinh"),
}


def progress(name):
    directory = ROOT / name
    stamp = directory / "progress.json"
    if stamp.is_file():
        return json.loads(stamp.read_text())
    resume = directory / "resume.pt"
    if resume.exists():
        # Legacy optimizer segments predate the lightweight progress file.
        import torch

        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        return {"step": state["step"], "active_seconds": state["active_seconds"]}
    return {"step": 0, "active_seconds": 0}


def slice_updates(name, architecture, remaining):
    from collections import deque
    from statistics import median

    path = ROOT / name / "updates.jsonl"
    fallback = {"nafx": 2.3, "nafnet": 2, "xrestormer": 12}[architecture]
    if path.exists():
        with path.open() as stream:
            rows = [json.loads(line) for line in deque(stream, maxlen=33)]
        if len(rows) >= 6:
            fallback = median(
                b["active_seconds"] - a["active_seconds"] for a, b in itertools.pairwise(rows)
            )
    seconds_per_update = max(0.1, fallback)
    quantum = max(3, min(250, round(240 / seconds_per_update)))
    # Finishing a short tail here avoids a second load of the optimizer and EMA.
    if 0 < remaining - quantum <= 60 / seconds_per_update:
        return remaining
    return min(remaining, quantum)


def review(name, step, ck):
    out = ROOT / name / f"preview-{step:06d}.json"
    if not out.exists():
        run(["scripts/preview_native_backbone.py", ck, out], ROOT / name / "preview.log")
    if json.loads(out.read_text())["checkpoint"]["loaded_sha256"] != digest(ck):
        raise ValueError(f"Preview binding mismatch {out}")
    if not (PREVIEWS / f"{name}-{out.name}").exists():
        run(
            ["scripts/report_native_learning_curves.py", PREVIEWS / "development.json"],
            ROOT / "learning-curves.log",
            gpu_required=False,
        )
    if (
        step in (150, 500, 2000)
        and (name not in ("nafnet", "nafx", "xrestormer") or step == 500)
        and not (PREVIEWS / f"photo-crops-{name}-{step:06d}.json").exists()
    ):
        run(
            ["scripts/review_native_learning_crops.py", step, PREVIEWS, "--run", name],
            ROOT / "learning-curves.log",
            gpu_required=False,
        )
    if step in (150, 2000):
        panel = PREVIEWS / f"{name}-{step:06d}"
        if not (panel / "calibrated-plaque.json").exists():
            run(["scripts/replay_native_backbone_plaque.py", ck, panel], ROOT / "plaque.log")
    if step in (10000, 80000) or (
        step == 2000 and any(name in pair for pair in PAIRED_PILOTS.values())
    ):
        evaluate_panel(name, step, ck)
        if step == 2000:
            for pair in PAIRED_PILOTS.values():
                if name not in pair:
                    continue
                labels = [f"native-{member}-{step:06d}" for member in pair]
                roots = [Path("docs/results") / label for label in labels]
                comparison = roots[1] / "matched-optimizer.json"
                if (
                    all((path / "primary.json").exists() for path in roots)
                    and not comparison.exists()
                ):
                    run(
                        [
                            "scripts/report_spectral_quality.py",
                            comparison,
                            *labels,
                            "--independent-donor",
                            DONORS[RUNS[name][0]],
                        ],
                        ROOT / name / "preview.log",
                        gpu_required=False,
                    )
    if name in ("nafx", "nafx-warm", "nafx-two") and step in (500, 10000, 80000):
        benchmark_ema(name, step, ck, PREVIEWS)
    originals = ("xrestormer", "nafnet", "nafx")
    if name in originals and all(
        (ROOT / f / f"preview-{step:06d}.json").exists() for f in originals
    ):
        if not (PREVIEWS / f"photo-crops-with-nafx-{step:06d}.json").exists():
            run(
                ["scripts/review_native_learning_crops.py", step, PREVIEWS, "--include-nafx"],
                ROOT / "learning-curves.log",
                gpu_required=False,
            )
        if step in (150, 500, 2000):
            review_fences(originals, step, PREVIEWS / f"ochanomizu-{step:06d}")
    if step in (150, 500):
        for label, pair in PAIRED_PILOTS.items():
            if name in pair and all((ROOT / f / out.name).is_file() for f in pair):
                review_fences(pair, step, PREVIEWS / f"ochanomizu-{label}-{step:06d}")


def review_checkpoint(name, step):
    ck = verified_endpoint(name, step)
    if ck is None:
        raise ValueError(f"Missing prior EMA {name} at {step}")
    for attempt in range(2):
        try:
            review(name, step, ck)
            return
        except subprocess.CalledProcessError:
            if attempt == 1:
                raise


def train_all(enqueue):
    queued = set()
    stalls = ROOT / "checkpoint-stalls.jsonl"
    lost_seconds = Counter()
    if stalls.exists():
        for item in map(json.loads, stalls.read_text().splitlines()):
            lost_seconds[item["run"]] += item.get("uncommitted_seconds", item["wall_seconds"])
    while True:
        active = json.loads(Path("configs/native-bakeoff-schedule.json").read_text())["active_runs"]
        if (
            not isinstance(active, list)
            or not active
            or len(set(active)) != len(active)
            or set(active) - RUNS.keys()
        ):
            raise ValueError(
                "Expected a nonempty list of unique, known active native training runs"
            )
        states = {name: progress(name) for name in RUNS}
        for name, state in states.items():
            for step in CHECKS:
                if step > state["step"]:
                    break
                if (name, step) not in queued:
                    enqueue(name, step)
                    queued.add((name, step))
        eligible = []
        for name in active:
            family, _share, limit, options = RUNS[name]
            if states[name]["step"] >= limit:
                continue
            tail = "asinh" if name == "nafnet-asinh" else "tanh"
            if options and not (ROOT / "warm-calibration" / f"{family}-{tail}.json").exists():
                continue
            eligible.append(name)
        if not eligible:
            if any(states[n]["step"] < RUNS[n][2] for n in active):
                raise RuntimeError("A warm-start calibration is missing")
            break
        name = min(
            eligible, key=lambda n: (states[n]["active_seconds"] + lost_seconds[n]) / RUNS[n][1]
        )
        family, _share, limit, options = RUNS[name]
        previous = states[name]["step"]
        until = next(s for s in CHECKS if s > previous)
        quantum = slice_updates(name, family, until - previous)
        print(datetime.now(UTC).isoformat(), name, previous, until, "slice", quantum, flush=True)
        stalled = run(
            [
                "scripts/train_native_backbone.py",
                family,
                "--run-name",
                name,
                *options,
                "--until",
                until,
                "--slice-steps",
                quantum,
            ],
            ROOT / f"train-{name}.log",
        )
        if stalled:
            stalled.update(
                recorded_utc=datetime.now(UTC).isoformat(), resume_step=progress(name)["step"]
            )
            with stalls.open("a") as log:
                log.write(json.dumps(stalled) + "\n")
            lost_seconds[name] += stalled["uncommitted_seconds"]
            print("Interrupted checkpoint write", stalled, flush=True)
            continue
        if progress(name)["step"] <= previous:
            raise RuntimeError(f"{name} optimizer did not advance")


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (ROOT / "training.lock").open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
    # Reviews and optimizer slices share the same GPU lock. A full-panel review
    # releases it between measurements, and CPU-only report generation can overlap training.
    failures = []

    with ThreadPoolExecutor(max_workers=1) as worker:

        def enqueue(name, step):
            def record_failure(future):
                if error := future.exception():
                    failures.append((name, step, repr(error)))
                    publish(ROOT / "pending-reviews.json", failures)

            worker.submit(review_checkpoint, name, step).add_done_callback(record_failure)

        train_all(enqueue)
    if failures:
        raise RuntimeError(f"Review(s) need attention: {failures}")


if __name__ == "__main__":
    main()
