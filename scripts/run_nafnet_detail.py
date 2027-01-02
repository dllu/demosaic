"""Serialize the original continuation and matched selective students on the local GPU."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from run_nafnet_continuation import label, speck_check
from run_native_bakeoff import evaluate_panel, run, verified_endpoint, wait_for_optimizer

WORK = ROOT / "dec26"
CONFIG = Path("configs/nafnet-detail.json")
FOLLOWUPS = False
PILOTS = False
RECONSTRUCTION = False
SENSOR = False
LEARNED = False
PRIORITY = False
REFINEMENT = False
RECOVERY = False


def status(state, **details):
    data = {
        "state": state,
        "utc": datetime.now(UTC).isoformat(),
        **details,
    }
    prefix = "pilot-" if PILOTS else "selective-" if FOLLOWUPS else ""
    if RECONSTRUCTION:
        prefix = "reconstruction-"
    if SENSOR:
        prefix = "sensor-"
    if LEARNED:
        prefix = "learned-"
    if PRIORITY:
        prefix = "priority-"
    if REFINEMENT:
        prefix = "refinement-"
    if RECOVERY:
        prefix = "recovery-"
    publish(WORK / (prefix + "status.json"), data)
    print(json.dumps(data), flush=True)


def wait_if_paused():
    flag = WORK / "selective.pause"
    if FOLLOWUPS and flag.exists():
        status("paused")
        while flag.exists():
            time.sleep(5)


def train(stage, plan, boundary):
    out = ROOT / plan["run_name"]
    slot = stage if stage in ("detail", "directional") else stage + "-native"
    source = (WORK / (slot + "-source")).resolve()
    if stage_plan(read(source / CONFIG), stage) != plan:
        raise ValueError("Frozen stage differs from the supervisor")
    ck = verified_endpoint(out.name, boundary)
    if ck:
        return ck
    wait_if_paused()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(source / p) for p in ("src", "scripts"))}
    cmd = [sys.executable, "-u", "scripts/train_nafnet_detail.py", stage, "--until", str(boundary)]
    status(
        "training",
        stage=stage,
        through=boundary,
        revision=(source / "REVISION").read_text().strip(),
    )
    with (out / "trainer.log").open("a", buffering=1) as log:
        started = time.time()
        with subprocess.Popen(
            cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as process:
            stalled = wait_for_optimizer(process, out, started)
        if stalled:
            with (out / "checkpoint-stalls.jsonl").open("a") as stream:
                print(json.dumps(stalled), file=stream)
            raise RuntimeError("Interrupted stalled optimizer write")
    ck = verified_endpoint(out.name, boundary)
    if not ck:
        raise RuntimeError("Incomplete optimizer boundary")
    return ck


def preview(ck):
    path = ck.parent / "previews" / (ck.stem + ".json")
    if not path.exists():
        run(["scripts/preview_native_backbone.py", ck, path], ck.parent / "preview.log")
    if read(path)["checkpoint"]["loaded_sha256"] != digest(ck):
        raise ValueError("Preview checkpoint differs")
    status("preview", checkpoint=ck.name, summary=read(path)["summary"])


def review(ck, parent, step):
    name = label(ck)
    out = Path("docs/results") / name
    log = ck.parent / "detail-review.log"
    status("evaluating", endpoint=name)
    evaluate_panel(ck.parent.name, step, ck, matched_parent=label(parent), repeat_bins=REFINEMENT)
    if REFINEMENT:
        bins = read(out / "repeat-bins.json")
        if bins["checkpoint_sha256"] != digest(ck) or bins["canonical_sha256"] != digest(
            out / "confirm-snr.json"
        ):
            raise ValueError("Repeat stratification does not match the evaluated EMA")
    if read(out / "training.json")["parent_ema_sha256"] != digest(parent):
        raise ValueError("Wrong comparison parent")
    speck_check(ck)
    for flag, filename in (("--ifc", "grid.json"), ("--ifc-open-sky", "open-sky-grid.json")):
        if not (out / filename).exists():
            run(
                [
                    "scripts/audit_spectral_tile_grid.py",
                    out / filename,
                    out / "cab-contrast.json",
                    name,
                    flag,
                    "--checkpoint",
                    ck,
                ],
                log,
            )
    run(["scripts/report_nafnet_continuation.py", ck], log, gpu_required=False)
    status("native inspection pending", report=str(out / "report.md"))
    publish(
        WORK / (name + "-review.json"),
        {
            "report": str(out / "report.md"),
            "checkpoint": digest(ck),
            "native_inspection": "pending",
        },
    )


def timing(ck, *, narrow=False):
    out = Path("docs/results") / label(ck)
    log = ck.parent / "timing.log"
    deps = os.pathsep.join(str(WORK / p) for p in ("onnx-deps", "onnx-libs"))
    keys = ["bounded", "single", "local"]
    if narrow:
        keys.append("local32")
    for key in keys:
        wait_if_paused()
        local = key in ("local", "local32")
        flags = ["--single-pass"] if key != "bounded" else []
        timing_flags = ["--local-pass"] if local else flags
        if key == "local32":
            flags.append("--narrow-overlap")
            timing_flags.append("--narrow-overlap")
        engine = out / (key + "-engine.json")
        if not engine.exists():
            run(
                [
                    "scripts/benchmark_native_engine.py",
                    "nafnet",
                    engine,
                    "--checkpoint",
                    ck,
                    "--size",
                    384 if local else 1024,
                    "--export-missing",
                    *flags,
                ],
                log,
                extra_pythonpath=deps,
            )
        binding = read(engine)
        if binding["checkpoint_sha256"] != digest(ck) or (
            local and binding["overlap"] != (32 if key == "local32" else 64)
        ):
            raise ValueError("Wrong engine checkpoint or overlap")
        for scene in ("cab", "platform"):
            wait_if_paused()
            path = out / f"{key}-{scene}.json"
            if not path.exists():
                run(
                    [
                        "scripts/time_native_raw_export.py",
                        ck,
                        path,
                        "--scene",
                        scene,
                        *timing_flags,
                    ],
                    log,
                )
            receipt = read(path)
            if (
                receipt["checkpoint"] != binding["checkpoint_sha256"]
                or receipt["benchmark_sha256"] != digest(engine)
                or receipt["scene"] != scene
                or not receipt["exports"]
            ):
                raise ValueError(f"Missing or unmatched full-frame measurement: {path}")

    if not (out / "context.json").exists():
        wait_if_paused()
        options = ["--narrow-overlap"] if narrow else []
        run(["scripts/audit_native_context.py", ck, out / "context.json", *options], log)
    context = read(out / "context.json")
    if context["checkpoint"] != digest(ck) or set(context["rows"]) != set(keys):
        raise ValueError("Context audit does not cover the timed policies")


def time_optical_graph(checkpoint, sha, *, replay_dir=None, size=384, engine=None, deep_fp8=False):
    """Reuse the timed local32 baseline, or keep a separate paired recheck as for FiLM."""
    out = Path("docs/results") / label(checkpoint)
    if (size != 384 or deep_fp8) and (replay_dir is None or engine is None):
        raise ValueError("Experimental geometry requires separate evidence")
    engine_sha = digest(engine or out / "local32-engine.json")
    log = replay_dir / "export.log" if replay_dir is not None else checkpoint.parent / "timing.log"
    for scene in ("cab", "platform"):
        hashes = set()
        sources = set()
        for policy in ("eager", "graph"):
            wait_if_paused()
            if replay_dir is not None:
                path = replay_dir / f"{scene}-{policy}.json"
            else:
                key = "local32-graph" if policy == "graph" else "local32"
                path = out / f"{key}-{scene}.json"
            flags = ["--native-optical-graph"] if policy == "graph" else []
            if not path.exists():
                run(
                    [
                        "scripts/time_native_raw_export.py",
                        checkpoint,
                        path,
                        "--scene",
                        scene,
                        "--local-pass",
                        "--narrow-overlap",
                        "--local-size",
                        size,
                        *(["--deep-fp8"] if deep_fp8 else []),
                        *flags,
                    ],
                    log,
                )
            evidence = read(path)
            rows = [r for r in evidence["exports"] if r["mode"] == "unified"]
            if (
                evidence["checkpoint"] != sha
                or evidence["benchmark_sha256"] != engine_sha
                or evidence["scene"] != scene
                or evidence["status"] != "completed paired full-frame exports"
                or len(rows) != 2
                or any(r["receipt"]["cuda_tile_graphs"] != int(policy == "graph") for r in rows)
            ):
                raise ValueError("Unexpected optical replay result")
            sources.add(evidence["source_sha256"])
            hashes.update(r["tiff_sha256"] for r in rows)
        if len(sources) != 1:
            raise ValueError(f"{scene} optical replay used different RAWs")
        if len(hashes) != 1:
            raise ValueError(f"{scene} optical replay changed the RGB16 file")


def run_stage(cfg, stage, parent, pending, *, through_first_snapshot=False, benchmark=True):
    plan = stage_plan(cfg, stage)
    selective = "teacher_sha256" in plan
    boundaries = [100, plan["snapshot_every"], plan["steps"] // 2]
    if REFINEMENT:
        boundaries.append(3 * plan["snapshot_every"])
    for boundary in (*boundaries, plan["steps"]):
        while True:
            try:
                ck = train(stage, plan, boundary)
                break
            except subprocess.CalledProcessError as e:
                if not selective or e.returncode != 75:
                    raise
                wait_if_paused()
        wait_if_paused()
        if boundary != plan["steps"]:
            preview(ck)
            if through_first_snapshot and boundary == plan["snapshot_every"]:
                # The next visit verifies both saved EMAs and resumes the same optimizer.
                return ck
    _, sha, recipe, _ = parent_endpoint(ck.parent, plan["steps"])
    if recipe["parent_ema_sha256"] != digest(parent) or any(
        recipe.get(k) != v for k, v in plan.items()
    ):
        raise ValueError("Wrong completed stage or parent")
    marker = WORK / (label(ck) + "-review.json")
    if marker.exists():
        record = read(marker)
        if record["checkpoint"] != sha or not Path(record["report"]).is_file():
            raise ValueError("Unmatched numerical review")
    else:
        wait_if_paused()
        review(ck, parent, plan["steps"])
    if not benchmark:
        return ck
    # An unavailable engine must not strand the following optimizer.
    try:
        status("timing", checkpoint=ck.name)
        timing(ck, narrow=selective)
        if (PRIORITY or REFINEMENT) and "sensor_architecture" in plan:
            time_optical_graph(ck, sha)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError):
        traceback.print_exc()
        pending.append(ck.name)
        filename = "selective-timings-pending.json" if FOLLOWUPS else "timings-pending.json"
        if PILOTS:
            filename = "pilot-timings-pending.json"
        if RECONSTRUCTION:
            filename = "reconstruction-timings-pending.json"
        if SENSOR:
            filename = "sensor-timings-pending.json"
        if PRIORITY:
            filename = "priority-timings-pending.json"
        if REFINEMENT:
            filename = "refinement-timings-pending.json"
        publish(WORK / filename, {"checkpoints": pending})
    return ck


def main():
    cfg = read(CONFIG)
    pending = []
    if FOLLOWUPS:
        upstream = cfg["directional"]
        teacher, sha, _, _ = parent_endpoint(ROOT / upstream["run_name"], upstream["steps"])
        if sha != cfg["selective"]["teacher_sha256"]:
            raise ValueError("Selective students require the pinned directional teacher")
        # The original transient service may have stopped before its last boundary.
        # Reuse its frozen trainer and skip verified work, including evaluation.
        run_stage(cfg, "student", teacher, pending)
        for stage in cfg["followups"]:
            run_stage(cfg, stage, teacher, pending)
    else:
        parent = parent_endpoint(
            ROOT / cfg["parent"], cfg["parent_step"], cfg["parent_recipe_sha256"]
        )[0]
        for stage in ("detail", "directional", "student"):
            parent = run_stage(cfg, stage, parent, pending)
    status(
        "training and numerical panels complete",
        timings_pending=pending,
        native_inspection="pending",
    )


def supervise():
    with (WORK / "queue.lock").open("a") as lock, (WORK / "selective.lock").open("a") as follower:
        if FOLLOWUPS:
            fcntl.flock(follower, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cfg = read(CONFIG)
            status("waiting for student queue", stages=cfg["followups"])
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(3):
            try:
                main()
                break
            except Exception as e:
                status("failed", attempt=attempt + 1, error=str(e))
                if attempt == 2:
                    raise
                traceback.print_exc()
                time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followups", action="store_true")
    FOLLOWUPS = parser.parse_args().followups
    supervise()
