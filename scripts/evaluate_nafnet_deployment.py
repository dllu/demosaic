"""Score real deployment engines on canonical crops, keeping these policies separate from FP32."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from evaluate_packed_research import INDEX_SHA, primary
from nafnet_continuation_data import read

from demosaic.cfa import unpack
from demosaic.inference import restore_tiled
from demosaic.naf_engine import load_naf_engine, narrow_directory
from demosaic.precision import ieee_fp32
from demosaic.release_models import QUALITY2_SHA256
from demosaic.unified_inference import load_unified


class EnginePanel:
    """The canonical 256 and 512 px sensors use the CLI's Bayer padding and tile blend."""

    def __init__(self, model, policy):
        self.model = model
        self.policy = policy

    def set_noise(self, shot, read):
        self.shot, self.read = shot, read

    def __call__(self, packed, variance, colors, wb, matrix):
        results = []
        mosaics = unpack(packed)[:, 0].cpu()
        for raw, phase, white, transform in zip(mosaics, colors, wb, matrix, strict=True):
            before = self.model.neural_engine.tiles
            rgb, stats = restore_tiled(
                self.model,
                raw,
                phase,
                wb=white,
                matrix=transform,
                shot=self.shot,
                read=self.read,
                **self.policy,
            )
            count = self.model.neural_engine.tiles - before
            if count != stats["tiles"] or count <= 0:
                raise RuntimeError("Unaccelerated deployment measurement")
            results.append(rgb)
        return torch.stack(results).to(packed.device)


@torch.inference_mode()
def evaluate(checkpoint, out, size, fp8):
    sha = digest(checkpoint)
    if size is None and (fp8 or sha != QUALITY2_SHA256):
        raise ValueError("Only Quality 2 uses the corrected eager control")
    model, state, policy = load_unified(checkpoint, sha, device="cuda", quality2=size is None)
    name = "Quality 2 read correction, CUDA IEEE FP32"
    engine = None
    if size is not None:
        directory = ROOT / "trt" / sha / narrow_directory(size, deep_fp8=fp8)
        engine = load_naf_engine(directory, model, state, policy, fp8_benchmark=fp8)
        if (policy["tile"], policy["overlap"], policy["batch_size"]) != (size, 32, 1):
            raise ValueError("Unexpected deployment layout")
        model = EnginePanel(model, policy)
        name = "TensorRT deep E4M3" if fp8 else "TensorRT FP16"
    files = [
        Path(__file__),
        Path("scripts/evaluate_packed_research.py"),
        Path("scripts/collect_scene_primary_compact.py"),
    ]
    files += [
        Path("src/demosaic") / v
        for v in (
            "unified_inference.py",
            "inference.py",
            "naf_engine.py",
            "unified_backbone.py",
            "native_detail.py",
            "native_optical.py",
            "read_likelihood.py",
            "directional_nafnet.py",
            "unified_gat.py",
            "sensor_optics.py",
            "sensor_architecture.py",
            "naf_context.py",
        )
    ]
    identity = {
        "checkpoint": sha,
        "engine": engine,
        "precision": name,
        "canonical": INDEX_SHA,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "tile": size,
        "overlap": 32 if size else None,
        "sources": {p.name: digest(p) for p in files},
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "primary.json"
    if path.exists():
        result = read(path)
        if result["identity"] != identity or result["observations_sha256"] != digest(
            out / "primary-rows.jsonl.gz"
        ):
            raise ValueError("Preserve prior measurements when the deployment policy changes")
        return
    start = time.monotonic()
    with ieee_fp32():
        report = primary(model, out, cache=ROOT / "dec26/recovery/panels" / key)
    report.update(
        identity=identity,
        precision=name,
        seconds=time.monotonic() - start,
        checkpoint={"sha256": sha, "step": state["step"], "weights": "EMA"},
        scope="Canonical sensor crops, zero lens field. No full-frame lens fitting or TIFF processing.",
    )
    publish(path, report)
    print(report["means"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=int, choices=(384, 416, 448))
    p.add_argument("--fp8", action="store_true")
    a = p.parse_args()
    evaluate(a.checkpoint, a.output, a.size, a.fp8)
