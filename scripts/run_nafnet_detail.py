"""Run the local three-stage experiment and its evaluations before the workstation cutoff."""

import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from nafnet_continuation_data import parent_endpoint, read
from run_nafnet_continuation import label, speck_check
from run_native_bakeoff import evaluate_panel, run, verified_endpoint, wait_for_optimizer

WORK = ROOT / "dec26"
CONFIG = Path("configs/nafnet-detail.json")
DEADLINE = datetime(2026, 12, 25, 23, 30, tzinfo=ZoneInfo("America/Los_Angeles"))


def status(state, **details):
    data = {
        "state": state,
        "utc": datetime.now(UTC).isoformat(),
        "stop": DEADLINE.isoformat(),
        **details,
    }
    publish(WORK / "status.json", data)
    print(json.dumps(data), flush=True)


def train(stage, plan, boundary):
    out = ROOT / plan["run_name"]
    source = (WORK / (stage + "-source")).resolve()
    if read(source / CONFIG)[stage] != plan:
        raise ValueError("Frozen stage differs from the supervisor")
    ck = verified_endpoint(out.name, boundary)
    if ck:
        return ck
    if time.time() >= DEADLINE.timestamp():
        raise TimeoutError("Window closed")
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
    evaluate_panel(ck.parent.name, step, ck, matched_parent=label(parent))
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


def timing(ck):
    out = Path("docs/results") / label(ck)
    log = ck.parent / "timing.log"
    deps = os.pathsep.join(str(WORK / p) for p in ("onnx-deps", "onnx-libs"))
    for key in ("bounded", "single", "local"):
        flags = ["--single-pass"] if key != "bounded" else []
        timing_flags = ["--local-pass"] if key == "local" else flags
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
                    384 if key == "local" else 1024,
                    "--export-missing",
                    *flags,
                ],
                log,
                extra_pythonpath=deps,
            )
        if read(engine)["checkpoint_sha256"] != digest(ck):
            raise ValueError("Wrong engine checkpoint")
        for scene in ("cab", "platform"):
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

    if not (out / "context.json").exists():
        run(["scripts/audit_native_context.py", ck, out / "context.json"], log)


def main():
    cfg = read(CONFIG)
    parent = parent_endpoint(ROOT / cfg["parent"], cfg["parent_step"], cfg["parent_recipe_sha256"])[
        0
    ]
    pending = []
    for stage in ("detail", "directional", "student"):
        plan = cfg[stage]
        for boundary in (100, plan["snapshot_every"], plan["steps"] // 2, plan["steps"]):
            ck = train(stage, plan, boundary)
            if boundary != plan["steps"]:
                preview(ck)
        parent_endpoint(ck.parent, plan["steps"])
        review(ck, parent, plan["steps"])
        # An unavailable engine must not strand the following optimizer.
        try:
            status("timing", checkpoint=ck.name)
            timing(ck)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
            traceback.print_exc()
            pending.append(ck.name)
            publish(WORK / "timings-pending.json", {"checkpoints": pending})
        parent = ck
    status(
        "training and numerical panels complete",
        timings_pending=pending,
        native_inspection="pending",
    )


if __name__ == "__main__":
    with (WORK / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(3):
            try:
                main()
                break
            except Exception as e:
                status("failed", attempt=attempt + 1, error=str(e))
                if attempt == 2 or time.time() >= DEADLINE.timestamp():
                    raise
                traceback.print_exc()
                time.sleep(60)
