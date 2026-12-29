"""Run the post-FiLM trials in priority order or in their original groups."""

import argparse
import fcntl
import subprocess
import time
import traceback
from pathlib import Path

import run_nafnet_detail as queue
from benchmark_sensor_backbones import ROOT, digest
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from run_nafnet_pilots import DONE
from run_native_bakeoff import run

# The recipe lists encode inheritance. Change execution order separately.
# In a pair, preview both first scheduled EMAs before finishing either run.
PRIORITY_ROUNDS = (
    ("multiscale",),
    ("generalbase", "innovation"),
    ("mosaic", "four"),
    ("profiles",),
    ("overlap",),
    ("edges",),
    ("sustain",),
    ("localfit",),
    ("precision",),
    ("combined",),
)


def group():
    # Current group, predecessor, predecessor's final stage, gradient probes.
    if queue.PRIORITY:
        return "priority", "pilot", "FiLM", ()
    if queue.LEARNED:
        return "learned", "sensor", "Combined", ("generalbase", "innovation")
    if queue.SENSOR:
        return "sensor", "reconstruction", "Sustain", ("combined", "precision")
    return "reconstruction", "pilot", "FiLM", ("profiles",)


def stages(cfg, name):
    if name == "priority":
        planned = [stage for batch in PRIORITY_ROUNDS for stage in batch]
        expected = cfg["reconstruction"] + cfg["sensor_trials"] + cfg["learned_trials"]
        if sorted(planned) != sorted(expected) or len(set(planned)) != len(planned):
            raise ValueError("Priority schedule must cover every post-FiLM trial once")
        return planned
    return cfg[
        {"pilot": "pilots", "sensor": "sensor_trials", "learned": "learned_trials"}.get(name, name)
    ]


def verified_teacher(cfg):
    direction = cfg["directional"]
    teacher, sha, _, _ = parent_endpoint(ROOT / direction["run_name"], direction["steps"])
    if sha != cfg["selective"]["teacher_sha256"]:
        raise ValueError("Unexpected Directional checkpoint")
    for stage in stages(cfg, group()[1]):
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


def replay_exports(cfg):
    """Compare current eager and graph paths under the same queue lock."""
    name = cfg["film"]["run_name"]
    checkpoint, sha, _, _ = parent_endpoint(ROOT / name, stage_plan(cfg, "film")["steps"])
    if read(queue.WORK / (queue.label(checkpoint) + "-review.json"))["checkpoint"] != sha:
        raise ValueError("Unexpected FiLM engine control")
    out = queue.WORK / "optical-replay"
    out.mkdir(exist_ok=True)
    for scene in ("cab", "platform"):
        hashes = set()
        for policy in ("eager", "graph"):
            queue.wait_if_paused()
            path = out / f"{scene}-{policy}.json"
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
                        *flags,
                    ],
                    out / "export.log",
                )
            evidence = read(path)
            rows = [r for r in evidence["exports"] if r["mode"] == "unified"]
            if (
                evidence["checkpoint"] != sha
                or evidence["scene"] != scene
                or evidence["status"] != "completed paired full-frame exports"
                or len(rows) != 2
                or any(r["receipt"]["cuda_tile_graphs"] != int(policy == "graph") for r in rows)
            ):
                raise ValueError("Unexpected optical replay result")
            hashes.update(r["tiff_sha256"] for r in rows)
        if len(hashes) != 1:
            raise ValueError(f"{scene} optical replay changed the RGB16 file")


def check_gradients(prefix, check, teacher):
    queue.wait_if_paused()
    queue.status(f"checking {prefix} gradients", stage=check, teacher=digest(teacher))
    run(
        ["scripts/benchmark_nafnet_pilot.py", "--stage", check],
        queue.WORK / f"{prefix}-checks.log",
    )


def execute(cfg):
    teacher = verified_teacher(cfg)
    queue.wait_if_paused()
    prefix, _, _, probes = group()
    for check in probes:
        check_gradients(prefix, check, teacher)
    pending = []
    if queue.LEARNED or queue.PRIORITY:
        queue.status("checking full-frame optical replay")
        try:
            replay_exports(cfg)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            # The experiment is optional and does not affect the training path.
            pending.append(f"FiLM optical replay: {error}")
            traceback.print_exc()
    if queue.PRIORITY:
        for batch in PRIORITY_ROUNDS:
            for stage in batch:
                # Only probe the imminent architectures. Sustain shares Profiles,
                # and the existing Multiscale job has already passed preflight.
                if stage not in ("multiscale", "sustain"):
                    check_gradients(prefix, stage, teacher)
            if len(batch) > 1:
                for stage in batch:
                    queue.run_stage(cfg, stage, teacher, pending, through_first_snapshot=True)
            for stage in batch:
                queue.run_stage(cfg, stage, teacher, pending)
    else:
        for stage in stages(cfg, prefix):
            queue.run_stage(cfg, stage, teacher, pending)
    queue.status(DONE, timings_pending=pending, native_inspection="pending")


def supervise():
    queue.RECONSTRUCTION = not (queue.SENSOR or queue.LEARNED or queue.PRIORITY)
    queue.FOLLOWUPS = True
    cfg = read(queue.CONFIG)
    work = queue.WORK
    name, predecessor, last, _ = group()
    planned = stages(cfg, name)
    for stage in planned:
        frozen = read(work / (stage + "-native-source") / queue.CONFIG)
        if stage_plan(frozen, stage) != stage_plan(cfg, stage):
            raise ValueError(f"Frozen plan differs for {stage}")
    with (work / f"{name}.lock").open("a") as own, (work / "queue.lock").open("a") as lock:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.status(f"waiting for {last} and its evaluations", stages=planned)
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
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--sensor", action="store_true")
    flags.add_argument("--learned", action="store_true")
    flags.add_argument("--priority", action="store_true")
    args = parser.parse_args()
    queue.SENSOR, queue.LEARNED = args.sensor, args.learned
    queue.PRIORITY = args.priority
    supervise()
