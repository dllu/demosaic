"""Build a deployment-only Encoder30 initialization from the pinned Directional EMA."""

import json
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest
from nafnet_continuation_data import parent_endpoint, read
from nafnet_detail_data import stage_plan
from safetensors import safe_open
from safetensors.torch import save_file

from demosaic.directional_nafnet import shrink
from demosaic.sensor_architecture import configure_sensor
from demosaic.unified_inference import load_unified

PROBE = ROOT / "dec26/depth-replay/encoder30-init.safetensors"


@torch.no_grad()
def prepare(cfg, path=PROBE, *, plan=None):
    if plan is None:
        plan = stage_plan(cfg, "encoder30")
    teacher = cfg["directional"]
    ck, sha, _, meta = parent_endpoint(ROOT / teacher["run_name"], teacher["steps"])
    if sha != plan["teacher_sha256"] or not (plan["joint_bound"] and plan["stage_film"]):
        raise ValueError("Unexpected depth probe parent or architecture")
    torch.manual_seed(plan["seed"])
    model = load_unified(ck, sha, device="cpu")[0]
    shrink(model, plan["student_blocks"])
    configure_sensor(model, plan["sensor_architecture"])
    # The auxiliary mosaic head is discarded at inference. Stage modulation starts at zero.
    model.enable_stage_film()
    model.joint_bound = True
    meta.pop("recipe")
    meta.update(
        step="0",
        parent_ema_sha256=sha,
        experiment="Encoder30 untrained timing only",
        native_student=json.dumps(plan["student_blocks"]),
        native_sensor_architecture=json.dumps(plan["sensor_architecture"], sort_keys=True),
        native_stage_film="sensor-v1",
        native_optical_readout="directional-bounded-v3",
    )
    if "tile_context" in plan:
        from demosaic.naf_context import attach_context

        attach_context(model, plan["tile_context"])
        meta.update(native_tile_context=plan["tile_context"], experiment="Attention timing only")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, tmp, metadata=meta)
        tmp.replace(path)
    with safe_open(path, framework="pt") as handle:
        if handle.metadata() != meta:
            raise ValueError("Wrong Encoder30 timing metadata")
    binding = digest(path)
    actual = load_unified(path, binding, device="cpu")[0].state_dict()
    if any(not torch.equal(v, actual[k]) for k, v in model.state_dict().items()):
        raise ValueError("Stale or changed Encoder30 probe weights")
    return path, binding


if __name__ == "__main__":
    torch.set_num_threads(3)
    print(prepare(read(Path("configs/nafnet-detail.json"))))
