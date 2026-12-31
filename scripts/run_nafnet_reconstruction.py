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
    ("general28", "gentle28"),
    ("general4",),
)
# Keep the original groups runnable and their frozen trainers intact.
DEFERRED = (
    "profiles",
    "sustain",
    "overlap",
    "mosaic",
    "edges",
    "localfit",
    "precision",
    "four",
    "combined",
)


def group():
    # Current group, predecessor, predecessor's final stage, gradient probes.
    if queue.REFINEMENT:
        return "refinement", "priority", "General4", ()
    if queue.PRIORITY:
        return "priority", "pilot", "FiLM", ()
    if queue.LEARNED:
        return "learned", "sensor", "Combined", ("generalbase", "innovation")
    if queue.SENSOR:
        return "sensor", "reconstruction", "Sustain", ("combined", "precision")
    return "reconstruction", "pilot", "FiLM", ("profiles",)


def stages(cfg, name):
    if name == "refinement":
        return cfg["refinement_trials"] + cfg["conditional_trials"]
    if name == "priority":
        planned = [stage for batch in PRIORITY_ROUNDS for stage in batch]
        expected = (
            cfg["reconstruction"]
            + cfg["sensor_trials"]
            + cfg["learned_trials"]
            + cfg["capacity_trials"]
        )
        classified = planned + list(DEFERRED)
        if sorted(classified) != sorted(expected) or len(set(classified)) != len(classified):
            raise ValueError("Schedule or explicitly defer every post-FiLM trial once")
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
    queue.time_optical_graph(checkpoint, sha, replay_dir=out)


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
    if queue.REFINEMENT:
        from nafnet_selection import select_combination
        from run_nafnet_refinement import (
            OUT,
            diagnostics,
            flat_decision,
            optional,
            paired_curve,
            pool_replay,
            replay_trained,
        )

        speed = diagnostics(cfg, teacher, pending)
        control = stage_plan(cfg, "general28")
        baseline = parent_endpoint(ROOT / control["run_name"], control["steps"])[0]
        finished = {"general28": baseline}
        gentle = stage_plan(cfg, "gentle28")
        finished["gentle28"] = parent_endpoint(ROOT / gentle["run_name"], gentle["steps"])[0]
        decisions = {"encoder30": speed}
        for stage in stages(cfg, prefix):
            if stage == "flat28":
                decisions[stage] = flat_decision(finished["noise28"])
                queue.publish(OUT / "flat28-decision.json", decisions[stage])
            if stage == "synthesis":
                decisions[stage] = select_combination(finished, teacher, OUT, queue.WORK)
            if stage in cfg["conditional_trials"] and not decisions[stage]["run"]:
                queue.status("skipped conditional trial", stage=stage, decision=decisions[stage])
                continue
            check_gradients(prefix, stage, teacher)
            ck = queue.run_stage(cfg, stage, teacher, pending)
            finished[stage] = ck
            paired_curve([baseline, ck], OUT / f"{stage}-vs-general28.json")
            if stage == "pairs28":
                optional(pending, pool_replay, ck)
            if stage == "flat28":
                paired_curve([finished["noise28"], ck], OUT / "flat28-vs-noise28.json")
            if stage == "encoder30" or (
                stage == "synthesis" and "encoder30" in decisions[stage]["factors"]
            ):
                replay_trained(ck, speed, pending)
    elif queue.PRIORITY:
        for batch in PRIORITY_ROUNDS:
            for stage in batch:
                # Only probe the imminent architectures. Multiscale has finished.
                if stage != "multiscale":
                    check_gradients(prefix, stage, teacher)
            if len(batch) > 1:
                for stage in batch:
                    queue.run_stage(cfg, stage, teacher, pending, through_first_snapshot=True)
            for stage in batch:
                queue.run_stage(cfg, stage, teacher, pending)
    else:
        for stage in stages(cfg, prefix):
            queue.run_stage(cfg, stage, teacher, pending)
    details = {}
    if queue.REFINEMENT:
        details = {
            "completed": list(finished),
            "skipped": [s for s in decisions if not decisions[s]["run"]],
        }
    queue.status(DONE, timings_pending=pending, native_inspection="pending", **details)


def supervise():
    queue.RECONSTRUCTION = not (queue.SENSOR or queue.LEARNED or queue.PRIORITY or queue.REFINEMENT)
    queue.FOLLOWUPS = True
    cfg = read(queue.CONFIG)
    work = queue.WORK
    name, predecessor, last, _ = group()
    planned = stages(cfg, name)
    for stage in planned:
        frozen = read(work / (stage + "-native-source") / queue.CONFIG)
        if stage == "synthesis":
            if frozen["synthesis"] != cfg["synthesis"] or any(
                stage_plan(frozen, key) != stage_plan(cfg, key)
                for key in ("general28", "gentle28", *planned)
                if key != stage
            ):
                raise ValueError("Frozen synthesis factors differ")
        elif stage_plan(frozen, stage) != stage_plan(cfg, stage):
            raise ValueError(f"Frozen plan differs for {stage}")
    with (work / f"{name}.lock").open("a") as own, (work / "queue.lock").open("a") as lock:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.status(
            f"waiting for {last} and its evaluations",
            stages=planned,
            **({"conditional": cfg["conditional_trials"]} if queue.REFINEMENT else {}),
            deferred=DEFERRED if queue.PRIORITY else (),
        )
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
    flags.add_argument("--refinement", action="store_true")
    args = parser.parse_args()
    queue.SENSOR, queue.LEARNED = args.sensor, args.learned
    queue.PRIORITY = args.priority
    queue.REFINEMENT = args.refinement
    supervise()
