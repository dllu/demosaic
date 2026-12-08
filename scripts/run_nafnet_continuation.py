"""Wait for both frozen inputs and supervise the GB10 training and evaluation chain."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from nafnet_continuation_data import CONFIG, frozen_photos, parent_endpoint, read
from run_native_bakeoff import evaluate_panel, run, verified_endpoint, wait_for_optimizer

REPO = Path.cwd()
WORK = ROOT / "continuation"
EXTERNAL = Path("/mnt/external/demosaic/workspace-cache/runs")


def status(state, **details):
    record = {"utc": datetime.now(UTC).isoformat(), "state": state, **details}
    publish(WORK / "status.json", record)
    print(json.dumps(record), flush=True)


def missing_inputs(cfg):
    name = cfg["parent"]
    path = ROOT / name / f"{name}-{cfg['parent_step']:06d}"
    required = [path.with_suffix(suffix) for suffix in (".json", ".safetensors")]
    root = Path(cfg["corpus"])
    required += [root / "completion.json", root / cfg["release"] / "receipt.json"]
    return [str(p) for p in required if not p.is_file()]


def train_to(stage, plan, boundary, source):
    out = ROOT / plan["run_name"]
    ck = verified_endpoint(out.name, boundary)
    if ck:
        return ck
    with (out / "trainer.log").open("a", buffering=1) as log:
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(str(source / p) for p in ("src", "scripts")),
        }
        cmd = [
            sys.executable,
            "-u",
            "scripts/train_nafnet_continuation.py",
            stage,
            "--until",
            str(boundary),
        ]
        started = time.time()
        status("training", stage=stage, through=boundary, log=str(out / "trainer.log"))
        with subprocess.Popen(
            cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as child:
            stalled = wait_for_optimizer(child, out, started)
        if stalled:
            with (out / "checkpoint-stalls.jsonl").open("a") as stream:
                print(json.dumps(stalled), file=stream)
            raise RuntimeError("Stalled optimizer write; restarting from the last committed save")
    ck = verified_endpoint(out.name, boundary)
    if ck is None:
        raise RuntimeError("Trainer exited before the requested EMA boundary")
    return ck


def label(ck):
    return "native-" + ck.stem


def event(key, **details):
    path = WORK / "events" / (key + ".json")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        publish(path, {"event": key, "utc": datetime.now(UTC).isoformat(), **details})


def speck_check(ck, *, decide=False):
    name = label(ck)
    fixed = Path(".cache/fixed-qualitative/runs")
    directory = Path("docs/results") / name / "shadow-specks"
    report = directory / "cab-specks.json"
    # Reuse the same label after full endpoint panels arrive for a former cab-only replay.
    replay = name if (fixed / name / "receipt.json").is_file() else name + "-cab"
    if report.exists():
        first = next(iter(read(report)["cases"].values()))["models"]
        if len(first) != 1 or next(iter(first)) not in (name, name + "-cab"):
            raise ValueError("Unexpected model in cab replay")
        replay = next(iter(first))
    log = ck.parent / "cab-tail.log"
    if not (fixed / replay / "receipt.json").exists():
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
                "--scene",
                "cab",
                "--label",
                replay,
            ],
            log,
        )
    if not report.exists():
        run(["scripts/audit_native_cab_specks.py", directory, "--run", replay, ck], log)
    audit = read(report)
    sha = digest(ck)
    reg = Path("configs/fixed-qualitative.json")
    scene = read(reg)["scenes"]["cab"]
    keys = {f"cab/{p}/{r}" for p in scene["profiles"] for r in scene["regions"]}
    if (
        set(audit["cases"]) != keys
        or audit["registry_sha256"] != digest(reg)
        or audit["board_sha256"] != digest(directory / "cab-specks.png")
    ):
        raise ValueError("Incomplete cab speck audit")
    counts = {}
    for k, case in audit["cases"].items():
        model = case["models"][replay]
        if model["checkpoint_sha256"] != sha:
            raise ValueError("Cab audit uses another EMA")
        counts[k] = {
            "original": model["original_specks"],
            "raw_copy": model["edited_specks"],
            "quality": case["quality_specks"],
        }
    if decide:
        decision = {
            "parent_ema_sha256": sha,
            "speck_audit_sha256": digest(report),
            "rule": "Enable if any original ROI exceeds the Quality count at the same prior.",
            "enabled": any(c["original"] > c["quality"] for c in counts.values()),
            "cases": counts,
        }
        path = WORK / "cab-tail-decision.json"
        if path.exists() and read(path) != decision:
            raise ValueError("The locked Stage-1B tail decision differs")
        publish(path, decision)
        publish(directory / "training-decision.json", decision)
    else:
        first = read(WORK / "cab-tail-decision.json")
        publish(
            directory / "vs-80k.json",
            {
                "parent_ema_sha256": first["parent_ema_sha256"],
                "candidate_ema_sha256": sha,
                "tail_augmentation": first["enabled"],
                "candidate_audit_sha256": digest(report),
                "cases": {
                    key: {"parent_original": first["cases"][key]["original"], **row}
                    for key, row in counts.items()
                },
            },
        )
    return report


def review(ck, step, parent=None):
    name = label(ck)
    out = Path("docs/results") / name
    parent_name = label(parent) if parent else None
    status("evaluating", endpoint=name)
    evaluate_panel(ck.parent.name, step, ck, matched_parent=parent_name)
    if parent is not None and read(out / "training.json")["parent_ema_sha256"] != digest(parent):
        raise ValueError("Canonical comparison uses the wrong matched parent")
    if ck.parent.name == read(CONFIG)["stage2"]["run_name"]:
        package = Path("src/demosaic")
        files = [
            "unified_backbone.py",
            "native_optical.py",
            "backbones/native_nafnet.py",
            "unified_radiometry.py",
            "noiseless_optics.py",
        ]
        publish(
            out / "fixed-optical-source.json",
            {
                "fixed_run_sha256": digest(out / "fixed-run.json"),
                "checkpoint_sha256": digest(ck),
                "implementation": {f: digest(package / f) for f in files},
            },
        )
    log = ck.parent / "continuation-review.log"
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
    event(name + "-review", endpoint=name, checkpoint=str(ck), report=str(out / "report.md"))


def main(source):
    cfg = read(CONFIG)
    if read(source / CONFIG) != cfg:
        raise ValueError("Installed training configuration differs from the queue")
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while missing := missing_inputs(cfg):
            status("waiting for prerequisites", missing=missing)
            time.sleep(120)
        # Let the existing parent scheduler finish its own endpoint reviews first.
        status("waiting for parent scheduler")
        with (ROOT / "queue.lock").open("a") as parent_queue:
            fcntl.flock(parent_queue, fcntl.LOCK_EX)
        parent, _, _, _ = parent_endpoint(
            ROOT / cfg["parent"], cfg["parent_step"], cfg["parent_recipe_sha256"]
        )
        frozen_photos(Path(cfg["corpus"]), cfg["release"], cfg["stage1b"]["seed"])
        if not Path("/mnt/external").is_mount() or not EXTERNAL.is_dir():
            raise RuntimeError("External run volume is unavailable")
        for stage in ("stage1b", "stage2"):
            name = cfg[stage]["run_name"]
            dest = EXTERNAL / name
            dest.mkdir(exist_ok=True)
            link = ROOT / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(dest, target_is_directory=True)
            if link.resolve(strict=True) != dest.resolve(strict=True):
                raise ValueError(f"Unexpected continuation output location {link}")
        initial_specks = speck_check(parent, decide=True)
        event("80k-cab-handoff", endpoint=label(parent), report=str(initial_specks))
        reviews = [(parent, cfg["parent_step"], None)]

        # Retry independent review failures after training. The GPU is released
        # between evaluations; a broken optional diagnostic cannot strand Stage 2.
        def attempt(item):
            try:
                review(*item)
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                AssertionError,
                subprocess.SubprocessError,
            ) as error:
                status("review pending", endpoint=label(item[0]), error=repr(error))
                event(label(item[0]) + "-review-failed", endpoint=label(item[0]), error=repr(error))
                return False
            return True

        pending = [item for item in reviews if not attempt(item)]
        for stage, boundaries in (
            ("stage1b", (250, 20000, 60000, 120000, 120250, 180000, 240000)),
            ("stage2", (250, 4000, 12000, 24000)),
        ):
            plan = cfg[stage]
            for boundary in boundaries:
                ck = train_to(stage, plan, boundary, source)
                preview = ck.with_suffix(".development.json")
                if not preview.exists():
                    try:
                        run(
                            ["scripts/preview_native_backbone.py", ck, preview],
                            ck.parent / "development.log",
                        )
                    except subprocess.CalledProcessError as error:
                        status("development preview pending", endpoint=label(ck), error=repr(error))
                if boundary in (20000, 120000, plan["steps"]):
                    result = speck_check(ck)
                    if boundary < plan["steps"]:
                        event(ck.stem + "-specks", endpoint=label(ck), report=str(result))
                if boundary in (250, 120250):
                    timing = ck.with_suffix(".throughput.json")
                    if not timing.exists():
                        with (ck.parent / "updates.jsonl").open() as stream:
                            rows = [
                                r
                                for r in map(json.loads, stream)
                                if boundary - 200 <= r["step"] <= boundary
                            ]
                        seconds = rows[-1]["active_seconds"] - rows[0]["active_seconds"]
                        publish(
                            timing,
                            {
                                "checkpoint_sha256": digest(ck),
                                "updates": 200,
                                "seconds": seconds,
                                "seconds_per_update": seconds / 200,
                                "examples_per_second": 200 * plan["batch"] / seconds,
                            },
                        )
                    event(ck.stem + "-timing", stage=stage, report=str(timing))
            item = (ck, plan["steps"], parent)
            if not attempt(item):
                pending.append(item)
            parent = ck
        while pending:
            pending = [item for item in pending if not attempt(item)]
            if pending:
                status("retrying endpoint evaluations", endpoints=[label(x[0]) for x in pending])
                time.sleep(600)
        status(
            "training and numerical evaluation complete",
            native_visual_inspection="tracked separately in each endpoint report",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Frozen training checkout")
    try:
        main(p.parse_args().source.resolve())
    except Exception as error:
        status("controller error", error=repr(error))
        event("recovery-" + datetime.now(UTC).strftime("%Y%m%d"), error=repr(error))
        raise
