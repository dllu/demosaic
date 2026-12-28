"""Serialize each group behind its predecessor and verify the completed reviews."""

import argparse
import fcntl
import time
import traceback
from pathlib import Path

import run_nafnet_detail as queue
from benchmark_sensor_backbones import ROOT, digest
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from run_nafnet_pilots import DONE
from run_native_bakeoff import run


def verified_teacher(cfg):
    direction = cfg["directional"]
    teacher, sha, _, _ = parent_endpoint(ROOT / direction["run_name"], direction["steps"])
    if sha != cfg["selective"]["teacher_sha256"]:
        raise ValueError("Unexpected Directional checkpoint")
    for stage in cfg["reconstruction" if queue.SENSOR else "pilots"]:
        plan = stage_plan(cfg, stage)
        ck, binding, recipe, _ = parent_endpoint(ROOT / plan["run_name"], plan["steps"])
        marker = read(queue.WORK / (queue.label(ck) + "-review.json"))
        if (
            recipe["parent_ema_sha256"] != sha
            or any(recipe.get(k) != v for k, v in plan.items())
            or marker["checkpoint"] != binding
            or not Path(marker["report"]).is_file()
        ):
            raise ValueError(f"Missing or inconsistent {stage} evaluation")
    return teacher


def execute(cfg):
    teacher = verified_teacher(cfg)
    queue.wait_if_paused()
    prefix = "sensor" if queue.SENSOR else "reconstruction"
    queue.status(f"checking {prefix} gradients", teacher=digest(teacher))
    for check in ("combined", "precision") if queue.SENSOR else ("profiles",):
        run(
            ["scripts/benchmark_nafnet_pilot.py", "--stage", check],
            queue.WORK / f"{prefix}-checks.log",
        )
    pending = []
    for stage in cfg["sensor_trials" if queue.SENSOR else "reconstruction"]:
        queue.run_stage(cfg, stage, teacher, pending)
    queue.status(DONE, timings_pending=pending, native_inspection="pending")


def supervise():
    queue.RECONSTRUCTION = not queue.SENSOR
    queue.FOLLOWUPS = True
    cfg = read(queue.CONFIG)
    work = queue.WORK
    stages = cfg["sensor_trials" if queue.SENSOR else "reconstruction"]
    name, predecessor, last = (
        ("sensor", "reconstruction", "Sustain")
        if queue.SENSOR
        else ("reconstruction", "pilot", "FiLM")
    )
    for stage in stages:
        frozen = read(work / (stage + "-native-source") / queue.CONFIG)
        if stage_plan(frozen, stage) != stage_plan(cfg, stage):
            raise ValueError(f"Frozen plan differs for {stage}")
    with (work / f"{name}.lock").open("a") as own, (work / "queue.lock").open("a") as lock:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.status(f"waiting for {last} and its evaluations", stages=stages)
        status = work / f"{predecessor}-status.json"
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if status.is_file() and read(status)["state"] == DONE:
                break
            # Allow the predecessor to resume after interruption.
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", action="store_true")
    queue.SENSOR = parser.parse_args().sensor
    supervise()
