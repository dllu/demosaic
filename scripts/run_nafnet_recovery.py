"""Run the matched depth, guidance and deployment trials after the frozen refinement queue."""

import fcntl
import statistics
import subprocess
import time
import traceback
from pathlib import Path

import nafnet_recovery as recipes
import run_nafnet_detail as queue
import run_nafnet_refinement as probes
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import copy_verified, publish
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from nafnet_selection import measures
from prepare_encoder30 import prepare
from report_spectral_quality import read_endpoint
from run_nafnet_pilots import DONE
from run_nafnet_reconstruction import check_gradients
from run_native_bakeoff import run

from demosaic.release_models import MODES, QUALITY2_SHA256, cached_checkpoint

RESULTS = Path("docs/results")
PRIOR = RESULTS / "nafnet-refinement"
OUT = RESULTS / "nafnet-recovery"
WORK = queue.WORK / "recovery"
CONTROL = OUT / "panels/quality2"
STAGES = (
    "blend30",
    "blend36",
    "ratecheck",
    "dualguide",
    "phaseguide",
    "attend",
    "starfit",
    "fp8fit",
    "longfit",
)


def checkpoint(cfg, stage):
    plan = stage_plan(cfg, stage)
    ck, sha, recipe, _ = parent_endpoint(ROOT / plan["run_name"], plan["steps"])
    if stage != "directional" and (
        recipe["parent_ema_sha256"] != cfg["selective"]["teacher_sha256"]
        or any(recipe.get(k) != v for k, v in plan.items())
        or read(queue.WORK / (queue.label(ck) + "-review.json"))["checkpoint"] != sha
    ):
        raise ValueError(f"Unmatched predecessor {stage}")
    return ck


def record(cfg, stage, choice, run_trial, evidence):
    """Write once. A restart cannot switch recipes when optional probes have been repaired."""
    path = WORK / f"{stage}.json"
    binding = {
        "stage": stage,
        "config_sha256": recipes.fingerprint(cfg),
        "recipe_source_sha256": digest(Path(recipes.__file__)),
    }
    if not path.exists():
        if run_trial:
            recipes.build_plan(cfg, stage, choice)
        publish(path, {**binding, "run": run_trial, "choice": choice, "evidence": evidence})
    decision = read(path)
    if any(decision[k] != v for k, v in binding.items()):
        raise ValueError("Recovery selection changed")
    copy_verified(path, OUT / path.name, digest(path))
    return decision


def optional(pending, func, *args):
    """A failed deployment experiment cannot certify speed or block the next independent trial."""
    try:
        return func(*args)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        traceback.print_exc()
        pending.append(f"{func.__name__} {args}: {error}")
        publish(WORK / "pending.json", {"pending": pending})
        return None


def panel(ck, layout=None):
    queue.wait_if_paused()
    queue.status("scoring deployment", checkpoint=ck.name, layout=layout)
    out = CONTROL if layout is None else OUT / "panels" / f"{ck.stem}-{layout}"
    args = ["scripts/evaluate_nafnet_deployment.py", ck, out]
    if layout is not None:
        args.extend(["--size", layout.split("-")[0]])
        if layout.endswith("-e4m3"):
            args.append("--fp8")
    log = WORK / "deploy.log"
    run(args, log)
    quality = read(RESULTS / "full-corpus-long100k-primary-v1/primary.json")
    _, conditions, primary = read_endpoint(out.parent, out.name, quality)
    if primary["checkpoint"]["sha256"] != digest(ck):
        raise ValueError("Deployment panel checkpoint mismatch")
    if layout:
        engine = probes.OUT / ck.stem / ("tile-" + layout) / "engine.json"
        if primary["identity"]["engine"] != digest(engine):
            raise ValueError("Engine differs from timed plan")
    controls = []
    if layout and (CONTROL / "primary.json").exists():
        controls.append(CONTROL)
    if layout and layout.endswith("-e4m3"):
        fp16 = out.with_name(out.name.removesuffix("-e4m3"))
        if (fp16 / "primary.json").exists():
            controls.append(fp16)
    for control in controls or [None]:
        name = control.name if control else "quality"
        inputs = [control, out] if control else [out]
        run(
            [
                "scripts/report_spectral_quality.py",
                out / f"vs-{name}.json",
                *(p.relative_to(RESULTS) for p in inputs),
            ],
            log,
            gpu_required=False,
        )
    conditions = {k: float(v) for k, v in conditions.items()}
    ordinary = [v for k, v in conditions.items() if k not in ("adc-only", "highlights")]
    if len(ordinary) != 5:
        raise ValueError("Unexpected photo conditions")
    return {
        **primary["means"],
        "iso12800": conditions["iso12800-prior"],
        "shadows": conditions["shadows"],
        "ordinary": statistics.mean(ordinary),
        "receipt": digest(out / "primary.json"),
    }


def fastest(speed):
    return min(
        speed["eligible"] or speed["layouts"],
        key=lambda k: max(speed["layouts"][k]["seconds"].values()),
        default=None,
    )


def evaluate_layouts(ck, depth, pending, *, build=True):
    if build:
        optional(pending, probes.geometry, ck, 384)
        if depth == 36:
            optional(pending, probes.geometry, ck, 384, True)
        else:
            optional(pending, probes.geometry, ck, 448)
    speed = probes.speed_decision(ck, digest(ck), include_fp8=True)
    # Never classify a partially rendered or mismatched implementation as fast.
    speed["eligible"] = [
        key
        for key in speed["eligible"]
        if max(speed["layouts"][key]["seconds"].values()) < 30
        and (probes.OUT / ck.stem / ("tile-" + key) / "fixed-run.json").is_file()
        and (probes.OUT / ck.stem / ("tile-" + key) / "context.json").is_file()
    ]
    speed["run"] = bool(speed["eligible"])
    speed["rule"] = "Both mean graph CLI times below 30 s with native and context receipts"
    layout = fastest(speed)
    panels = {}
    for key in ("384", "384-e4m3") if depth == 36 else (layout,):
        if key in speed["layouts"]:
            panels[key] = optional(pending, panel, ck, key)
    return {"speed": speed, "layout": layout, "panels": panels}


def metrics(ck, curve, deployment=None):
    row = measures(ck, curve, RESULTS)
    leakage = read(RESULTS / queue.label(ck) / "crossing-leakage.json")
    row["intact"] = leakage["summary"][ck.stem]["intact"]["signed_transfer"]["mean"]
    if deployment:
        row["deployment"] = deployment
        key = deployment["layout"]
        selected = deployment["panels"].get(key)
        row["fast"] = bool(selected and key in deployment["speed"]["eligible"])
        if selected:
            row["canonical"] = {k: row[k] for k in selected if k in row}
            row.update(selected)
    return row


def warm(ck):
    return {"run_name": ck.parent.name, "step": 12000, "sha256": digest(ck)}


def next_trial(stage, common, choices, leader):
    if stage in ("blend30", "blend36"):
        return dict(**common, depth=int(stage[-2:]), rate=3e-5, extras=[])
    choice = choices[leader].copy()
    if stage == "ratecheck":
        choice["rate"] = 6e-5
    if stage in ("dualguide", "phaseguide", "attend"):
        choice["extras"] = [*choice["extras"], stage]
    return choice


def compare_public(ck, layout):
    """Time both public modes with the deployed model on each full sensor."""
    if not layout:
        raise ValueError("No timed layout to compare")
    out = OUT / "public" / ck.stem / layout
    out.mkdir(parents=True, exist_ok=True)
    engine = probes.OUT / ck.stem / ("tile-" + layout) / "engine.json"
    expected = {
        "quality": MODES["quality"].sha256,
        "quality2": QUALITY2_SHA256,
        "unified": digest(ck),
    }
    for scene in ("cab", "platform"):
        queue.wait_if_paused()
        queue.status("comparing both public modes", scene=scene, checkpoint=ck.name, layout=layout)
        path = out / f"{scene}.json"
        if not path.exists():
            run(
                [
                    "scripts/time_native_raw_export.py",
                    ck,
                    path,
                    "--scene",
                    scene,
                    "--both-controls",
                    "--native-optical-graph",
                    "--local-pass",
                    "--narrow-overlap",
                    "--local-size",
                    layout.split("-")[0],
                    *(["--deep-fp8"] if layout.endswith("-e4m3") else []),
                ],
                WORK / "public.log",
            )
        r = read(path)
        previous = read(engine.parent / f"{scene}-graph.json")
        if (
            r["scene"] != scene
            or r["source_sha256"] != previous["source_sha256"]
            or r["benchmark_sha256"] != digest(engine)
            or r["checkpoint"] != expected["unified"]
            or r["status"] != "completed paired full-frame exports"
            or len(r["exports"]) != 6
        ):
            raise ValueError("Public comparison is not matched")
        for mode, sha in expected.items():
            rows = [v for v in r["exports"] if v["mode"] == mode]
            if (
                len(rows) != 2
                or any(v["checkpoint"] != sha for v in rows)
                or len({v["tiff_sha256"] for v in rows}) != 1
            ):
                raise ValueError(f"Unmatched {mode} controls")
            if mode == "unified" and {v["tiff_sha256"] for v in rows} != {
                v["tiff_sha256"] for v in previous["exports"] if v["mode"] == mode
            }:
                raise ValueError("Repeat measurement changed the candidate output")


def execute(cfg, predecessor):
    pending = []
    teacher = checkpoint(cfg, "directional")
    if digest(teacher) != cfg["selective"]["teacher_sha256"]:
        raise ValueError("Wrong Directional parent")
    base = checkpoint(cfg, "general28")
    prior = {}
    for stage in (
        "general28",
        "anchor28",
        "pairs28",
        "noise28",
        "profile28",
        "flat28",
        "encoder30",
    ):
        if stage in predecessor["skipped"]:
            continue
        if stage not in predecessor["completed"]:
            raise ValueError(f"Missing {stage}")
        path = "general28-curve.json" if stage == "general28" else f"{stage}-vs-general28.json"
        prior[stage] = metrics(checkpoint(cfg, stage), PRIOR / path)
    common = recipes.common_factors(prior)
    probes.OUT = PRIOR
    controls = {
        "quality2": optional(pending, panel, cached_checkpoint("quality2")),
        "directional": evaluate_layouts(teacher, 36, pending, build=False),
    }
    if "encoder30" in prior:
        controls["encoder30"] = evaluate_layouts(
            checkpoint(cfg, "encoder30"), 30, pending, build=False
        )
    for name in ("directional", "encoder30"):
        if name in controls and controls[name].get("layout"):
            optional(pending, compare_public, checkpoint(cfg, name), controls[name]["layout"])
    publish(OUT / "controls.json", controls)
    probes.OUT = OUT
    leader = None
    choices, rows, finished = {}, {}, {}
    skipped = []
    for stage in STAGES:
        queue.wait_if_paused()
        selected = leader
        evidence = {"reference": leader}
        run_trial = True
        if stage in ("blend30", "blend36"):
            evidence["predecessors"] = prior
        if stage == "fp8fit":
            if choices[leader]["depth"] != 36:
                selected = "blend36"
            dep = rows[selected]["deployment"]
            key = "384-e4m3"
            # Require a real calibrated and timed pair before attempting QAT.
            run_trial = bool(
                key in dep["speed"]["eligible"]
                and dep["panels"].get(key)
                and dep["panels"].get("384")
            )
            evidence["reference"] = selected
        choice = next_trial(stage, common, choices, selected)
        if selected:
            evidence["scores"] = rows[selected]
        if stage == "ratecheck":
            evidence["depth_comparison"] = {s: rows[s] for s in ("blend30", "blend36")}
        if stage == "attend":
            ref = rows[selected]
            run_trial = (
                ref["repeat"] < 32.93374268 or ref["green"] > 3.911806 or ref["chroma"] > 3.747284
            )
            # Time the head on the same 30-block trunk with the larger CLI margin.
            if choice["depth"] != 30:
                selected = "blend30"
                choice = next_trial(stage, common, choices, selected)
                evidence["attention_control"] = selected
            if run_trial and not (WORK / "attend.json").exists():
                probe, sha = prepare(
                    cfg,
                    WORK / "attention-init.safetensors",
                    plan=recipes.build_plan(cfg, stage, choice),
                )
                for size in (384, 448):
                    optional(pending, probes.geometry, probe, size)
                timing = probes.speed_decision(probe, sha)
                evidence["attention_timing"] = timing
                run_trial = any(
                    max(timing["layouts"][key]["seconds"].values()) < 30
                    for key in timing["eligible"]
                )
        if stage in ("starfit", "fp8fit"):
            choice["warm_parent"] = warm(finished[selected])
            if stage == "fp8fit" and run_trial:
                engine = OUT / finished[selected].stem / "tile-384-e4m3/engine.json"
                calibration = read(engine)["deep_fp8"]["scales"]
                choice["input_peaks"] = {k: v["input"] * 448 for k, v in calibration.items()}
                evidence["calibration"] = digest(engine)
        if stage == "longfit":
            # Check the same inference policy at all three ages.
            if rows[selected]["deployment"].get("layout"):
                optional(
                    pending,
                    compare_public,
                    finished[selected],
                    rows[selected]["deployment"]["layout"],
                )
            run_trial = rows[selected]["fast"]
            if run_trial and not (WORK / "longfit.json").exists():
                early = probes.intermediate(cfg, selected, 6000, teacher)
                middle = probes.intermediate(cfg, selected, 9000, teacher)
                curve = OUT / f"{selected}-learning.json"
                probes.paired_curve([early, middle, finished[selected]], curve)
                end = metrics(finished[selected], curve)
                end["fast"] = True
                first = metrics(early, curve)
                mid = metrics(middle, curve)
                evidence.update(early=first, middle=mid, final=end)
                run_trial = recipes.extendable(end, first) and all(
                    end[k] >= mid[k] - 0.005 for k in ("photo", "ordinary")
                )
        decision = record(cfg, stage, choice, run_trial, evidence)
        if not decision["run"]:
            skipped.append(stage)
            queue.status("conditional trial skipped", stage=stage)
            continue
        choice = decision["choice"]
        choices[stage] = choice
        parent = teacher
        if "warm_parent" in choice:
            w = choice["warm_parent"]
            parent = parent_endpoint(ROOT / w["run_name"], w["step"])[0]
            if digest(parent) != w["sha256"]:
                raise ValueError("Changed fine-tuning parent")
        check_gradients("recovery", stage, teacher)
        ck = queue.run_stage(cfg, stage, parent, pending, benchmark=False)
        finished[stage] = ck
        curve = OUT / f"{stage}-vs-general28.json"
        probes.paired_curve([base, ck], curve)
        deployment = evaluate_layouts(ck, choice["depth"], pending)
        row = metrics(ck, curve, deployment)
        rows[stage] = row
        if stage in ("blend30", "blend36"):
            leader = recipes.choose_depth(rows)
        elif stage in ("ratecheck", "dualguide", "phaseguide", "attend") and recipes.accept_change(
            stage, row, rows[leader]
        ):
            leader = stage
        publish(
            OUT / "results.json",
            {
                "rows": rows,
                "selected_screen": leader,
                "skipped": skipped,
                "pending": pending,
                "native_inspection": "pending",
            },
        )
    queue.status(
        DONE,
        completed=list(finished),
        skipped=skipped,
        selected_screen=leader,
        pending=pending,
        native_inspection="pending",
    )


def supervise():
    queue.FOLLOWUPS = queue.REFINEMENT = queue.RECOVERY = True
    cfg = read(queue.CONFIG)
    if tuple(cfg["recovery_trials"]) != STAGES:
        raise ValueError("Expected the matched recovery order")
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for stage in STAGES:
        source = queue.WORK / f"{stage}-native-source"
        if read(source / queue.CONFIG) != cfg or digest(
            source / "scripts/nafnet_recovery.py"
        ) != digest(Path(recipes.__file__)):
            raise ValueError(f"Frozen recovery sources differ for {stage}")
    with (
        (queue.WORK / "recovery.lock").open("a") as own,
        (queue.WORK / "queue.lock").open("a") as lock,
    ):
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.status(
            "waiting for refinement and its evaluations",
            stages=STAGES,
            conditional=["attend", "fp8fit", "longfit"],
        )
        status = queue.WORK / "refinement-status.json"
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if status.is_file() and read(status)["state"] == DONE:
                break
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(60)
        for attempt in range(3):
            try:
                execute(cfg, read(status))
                return
            except Exception as error:
                traceback.print_exc()
                queue.status(
                    "failed" if attempt == 2 else "retrying", reason=str(error), attempt=attempt + 1
                )
                if attempt == 2:
                    raise
                time.sleep(60)


if __name__ == "__main__":
    supervise()
