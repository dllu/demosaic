"""Time untouched Directional EMA weights and two subsets without optimizer updates."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest
from run_native_bakeoff import run
from safetensors import safe_open
from safetensors.torch import save_file

from demosaic.directional_nafnet import shrink
from demosaic.unified_inference import load_unified

WORK = ROOT / "dec26" / "depth-replay"
TEACHER = ROOT / "nafnet-directional" / "nafnet-directional-024000.safetensors"


def prepare():
    cfg = json.loads(Path("configs/nafnet-detail.json").read_text())["selective"]
    sha = cfg["teacher_sha256"]
    with safe_open(TEACHER, framework="pt") as f:
        meta = f.metadata()
    # The EMA tensors are copied verbatim. Neither subset is a trained endpoint.
    meta.pop("recipe")
    meta.update(step="0", parent_ema_sha256=sha, experiment="untrained depth timing only")
    paths = {}
    for depth in (26, 28):
        model = load_unified(TEACHER, sha, device="cpu")[0]
        selection = cfg["student_blocks"].copy()
        if depth == 28:
            selection[3] = sorted([*selection[3], 3, 6])
        shrink(model, selection)
        path = WORK / f"directional-subset-{depth}.safetensors"
        if not path.exists():
            save_file(
                {k: v.contiguous() for k, v in model.state_dict().items()},
                path,
                metadata={**meta, "native_student": json.dumps(selection)},
            )
        binding = digest(path)
        with safe_open(path, framework="pt") as f:
            if f.metadata() != {**meta, "native_student": json.dumps(selection)}:
                raise ValueError(f"Wrong subset binding for {path}")
        check = load_unified(path, binding, device="cpu")[0].state_dict()
        if any(not torch.equal(check[k], v) for k, v in model.state_dict().items()):
            raise ValueError(f"Reload changed {path}")
        paths[depth] = path, binding
    paths[36] = TEACHER, sha
    return paths


def measure(paths):
    # The caller holds training.lock across the screen. Avoid re-locking it in run().
    deps = os.pathsep.join(str(WORK.parent / p) for p in ("onnx-deps", "onnx-libs"))
    for depth, (ck, sha) in paths.items():
        engine = ROOT / "trt" / sha / "local-pass-32" / "benchmark.json"
        if (WORK.parent / "selective.pause").exists():
            return
        if not engine.exists():
            run(
                [
                    "scripts/benchmark_native_engine.py",
                    "nafnet",
                    WORK / f"engine-{depth}.json",
                    "--checkpoint",
                    ck,
                    "--size",
                    384,
                    "--single-pass",
                    "--narrow-overlap",
                    "--export-missing",
                ],
                WORK / "screen.log",
                gpu_required=False,
                extra_pythonpath=deps,
            )
        if json.loads(engine.read_text())["checkpoint_sha256"] != sha:
            raise ValueError(f"Wrong engine for {ck}")
        for scene in ("cab", "platform"):
            if (WORK.parent / "selective.pause").exists():
                return
            path = WORK / f"{scene}-{depth}.json"
            if not path.exists():
                run(
                    [
                        "scripts/time_native_raw_export.py",
                        ck,
                        path,
                        "--scene",
                        scene,
                        "--local-pass",
                        "--narrow-overlap",
                        "--native-optical-graph",
                    ],
                    WORK / "screen.log",
                    gpu_required=False,
                )
            receipt = json.loads(path.read_text())
            rows = [r for r in receipt["exports"] if r["mode"] == "unified"]
            if (
                receipt["checkpoint"] != sha
                or receipt["benchmark_sha256"] != digest(engine)
                or receipt["scene"] != scene
                or len(rows) != 2
                or any(r["receipt"]["cuda_tile_graphs"] != 1 for r in rows)
            ):
                raise ValueError(f"Missing or unmatched replay for {path}")
            print(depth, scene, [r["end_to_end_seconds"] for r in rows], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", action="store_true", help="Wait for the GPU and time exports")
    WORK.mkdir(exist_ok=True, parents=True)
    args = parser.parse_args()
    with (WORK / "probe.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = prepare()
        print(paths, flush=True)
        if args.time:
            with (ROOT / "training.lock").open("a") as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX)
                measure(paths)
