"""Wait for the locked Envelope queue, run controls, then the matched pilots."""

import fcntl
import os
import statistics
import subprocess
import time
import traceback
from pathlib import Path

import run_nafnet_detail as queue
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from run_native_bakeoff import run

from demosaic.inference import positions
from demosaic.naf_engine import trial_name

OUT = Path("docs/results/nafnet-pilots")
DONE = "training and numerical panels complete"


def parents(cfg):
    teacher = cfg["directional"]
    parent, sha, _, _ = parent_endpoint(ROOT / teacher["run_name"], teacher["steps"])
    if sha != cfg["selective"]["teacher_sha256"]:
        raise ValueError("Unexpected Directional teacher")
    plan = stage_plan(cfg, "envelope")
    ck, binding, recipe, _ = parent_endpoint(ROOT / plan["run_name"], plan["steps"])
    marker = read(queue.WORK / (queue.label(ck) + "-review.json"))
    if (
        any(recipe.get(k) != v for k, v in plan.items())
        or recipe["parent_ema_sha256"] != sha
        or marker["checkpoint"] != binding
        or not Path(marker["report"]).is_file()
    ):
        raise ValueError("Missing or inconsistent Envelope review")
    return parent, ck


def estimate_trial(record):
    # Ranking proxy only. Time the chosen policy on both actual exports.
    size, batch = record["size"], record["batch_size"]
    if not (
        record["overlap"] == 64
        and record["single_pass"]
        and len(record["rows"]) == 3
        and all(0 <= row["engine"]["rms"] <= 0.001 for row in record["rows"])
        and (batch == 1 or 0 <= record["singleton_rms"] <= 0.001)
    ):
        raise ValueError("Precision or geometry gate failed")
    h, w = [len(positions((v + 63) // 64 * 64, size, size - 64)) for v in (8746, 11662)]
    ms = statistics.median(t for row in record["rows"] for t in row["engine"]["warmed_ms"])
    return ms * ((h * w + batch - 1) // batch) / 1000


def speed(ck, *, matched=None):
    folder = OUT / ("speed" if matched is None else "speed-directional")
    folder.mkdir(parents=True, exist_ok=True)
    sha = digest(ck)
    log = queue.WORK / "pilot-speed.log"
    deps = os.pathsep.join(str(queue.WORK / p) for p in ("onnx-deps", "onnx-libs"))
    ranks, flags, failures = {}, {}, {}
    if matched is None:
        candidates = [(512, 1, 2, False)]
        candidates.extend(
            (size, batch, 4, replay)
            for size in (384, 512)
            for batch in (4, 8)
            for replay in (False, True)
        )
    else:
        # Fix the policy selected on Envelope before measuring the larger teacher.
        candidates = [matched]
    for size, batch, level, replay in candidates:
        queue.wait_if_paused()
        key = trial_name(size, batch, level, replay)
        extra = ["--batch-size", batch, "--builder-level", level] + (
            ["--trunk-replay"] if replay else []
        )
        flags[key] = ["--trial-size", size, *extra]
        engine = folder / (key + "-engine.json")
        queue.status("screening TensorRT", checkpoint=ck.name, trial=key)
        try:
            if not engine.is_file():
                run(
                    [
                        "scripts/benchmark_native_engine.py",
                        "nafnet",
                        engine,
                        "--checkpoint",
                        ck,
                        "--single-pass",
                        "--export-missing",
                        "--size",
                        size,
                        *extra,
                    ],
                    log,
                    extra_pythonpath=deps,
                )
            record = read(engine)
            if (
                record["checkpoint_sha256"] != sha
                or trial_name(
                    record["size"],
                    record["batch_size"],
                    record["builder_level"],
                    record["trunk_replay"],
                )
                != key
                or digest(ROOT / "trt" / sha / key / "benchmark.json") != digest(engine)
            ):
                raise ValueError("Mismatched experiment")
            ranks[key] = estimate_trial(record)
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            failures[key] = str(error)
    choices = [k for k in ranks if read(folder / (k + "-engine.json"))["batch_size"] > 1]
    control = trial_name(512, 1, 2, False)
    selected = ([control] if control in ranks else []) + (
        [min(choices, key=ranks.get)] if choices else []
    )
    publish(
        folder / "screen.json",
        {
            "checkpoint": sha,
            "compute_proxy_seconds": ranks,
            "selected": selected,
            "failed": failures,
        },
    )
    for key in selected:
        for scene in ("cab", "platform"):
            queue.wait_if_paused()
            queue.status("timing trial", trial=key, scene=scene)
            output = folder / f"{key}-{scene}.json"
            if not output.is_file():
                run(
                    [
                        "scripts/time_native_raw_export.py",
                        ck,
                        output,
                        "--scene",
                        scene,
                        *flags[key],
                    ],
                    log,
                )
            r = read(output)
            if (
                r["checkpoint"] != sha
                or r["benchmark_sha256"] != digest(folder / (key + "-engine.json"))
                or r["scene"] != scene
                or len(r["exports"]) != 4
            ):
                raise ValueError("Unmatched trial export")
    if failures or len(selected) != (2 if matched is None else 1):
        raise RuntimeError(f"Review trial failures in {folder}/screen.json")


def execute(cfg):
    teacher, ck = parents(cfg)
    OUT.mkdir(exist_ok=True, parents=True)
    log = queue.WORK / "pilot-checks.log"
    queue.wait_if_paused()
    queue.status("checking pilot gradients")
    run(["scripts/benchmark_nafnet_pilot.py"], log)
    pending = []
    for key in ("diagnostics", "speed", "speed-directional"):
        queue.wait_if_paused()
        measured = teacher if key == "speed-directional" else ck
        queue.status(key, checkpoint=measured.name)
        try:
            if key == "diagnostics":
                if not (OUT / "diagnostics.json").is_file():
                    run(["scripts/audit_nafnet_pilots.py", OUT], log)
                if read(OUT / "diagnostics.json")["models"]["envelope"]["binding"][
                    "loaded_sha256"
                ] != digest(ck):
                    raise ValueError("Mismatched diagnostic")
            elif key == "speed":
                speed(ck)
            else:
                folder = OUT / "speed"
                screen = read(folder / "screen.json")
                if screen["checkpoint"] != digest(ck):
                    raise ValueError("Wrong speed comparison")
                best = [read(folder / (k + "-engine.json")) for k in screen["selected"]]
                batched = [r for r in best if r["batch_size"] > 1]
                if len(batched) != 1:
                    raise ValueError("No verified batched policy")
                speed(
                    teacher,
                    matched=tuple(
                        batched[0][k]
                        for k in ("size", "batch_size", "builder_level", "trunk_replay")
                    ),
                )
        except (
            ValueError,
            KeyError,
            RuntimeError,
            OSError,
            subprocess.CalledProcessError,
        ) as error:
            traceback.print_exc()
            pending.append(key)
            publish(
                queue.WORK / f"pilot-{key}-pending.json",
                {"checkpoint": digest(measured), "error": str(error)},
            )
    for stage in cfg["pilots"]:
        queue.run_stage(cfg, stage, teacher, pending)
    queue.status(DONE, pending=pending, native_inspection="pending")


def supervise():
    queue.PILOTS = queue.FOLLOWUPS = True
    cfg = read(queue.CONFIG)
    work = queue.WORK
    for stage in cfg["pilots"]:
        source = work / (stage + "-native-source")
        if stage_plan(cfg, stage) != stage_plan(read(source / queue.CONFIG), stage):
            raise ValueError("Frozen pilot plan mismatch")
    with (work / "pilot.lock").open("a") as own, (work / "queue.lock").open("a") as lock:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.status("waiting for Envelope and its evaluations", stages=cfg["pilots"])
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = work / "selective-status.json"
            if state.is_file() and read(state)["state"] == DONE:
                break
            # The predecessor may have exited early. Leave its lock free for recovery.
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(60)
        for attempt in range(3):
            try:
                execute(cfg)
                return
            except Exception as error:
                queue.status("failed", attempt=attempt + 1, error=str(error))
                if attempt == 2:
                    raise
                traceback.print_exc()
                time.sleep(60)


if __name__ == "__main__":
    supervise()
