"""Export a static hidden trunk for the GB10 deployment benchmark."""

import argparse
import copy
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, WEIGHTS, digest, initialize
from safetensors import safe_open

from demosaic.naf_engine import native_trunk_sources
from demosaic.unified_inference import load_unified


def graph_path(family, height, width, checkpoint_sha=None):
    shape = str(height) if height == width else f"{height}x{width}"
    directory = ROOT / "trt"
    if checkpoint_sha:
        directory /= checkpoint_sha
        sources = {
            **native_trunk_sources(),
            "native_warm": digest(Path(__file__).resolve().parents[1] / "src/demosaic/backbones/native_warm.py"),
            "exporter": digest(__file__),
            "torch": str(torch.__version__),
        }
        identity = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        shape += f"-{identity[:16]}"
    return directory / f"{family}-{shape}.onnx"


def model_for_export(family, checkpoint, device):
    if checkpoint is None:
        return initialize(family, device=device)[0], None
    with safe_open(checkpoint, framework="pt") as handle:
        if handle.metadata().get("backbone") != family:
            raise ValueError("Checkpoint and requested backbone differ")
    sha = digest(checkpoint)
    return load_unified(checkpoint, sha, device=device)[0], sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=WEIGHTS)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Export this trained EMA in its own content-addressed directory",
    )
    p.add_argument("--size", type=int, default=384)
    p.add_argument(
        "--width", type=int, help="Rectangular hidden patch width, default equal to height"
    )
    args = p.parse_args()
    width = args.size if args.width is None else args.width
    if any(v % 64 or v <= 0 for v in (args.size, width)):
        p.error("Use a positive multiple of 64")
    torch.set_num_threads(2)
    model, checkpoint_sha = model_for_export(args.family, args.checkpoint, "cpu")
    # FP32 measurement embed / RGB projection sit outside this engine.
    trunk = copy.deepcopy(model.backbone).eval().half()
    channels = model.stem.out_channels
    path = graph_path(args.family, args.size, width, checkpoint_sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".onnx", delete=False) as staging:
        tmp = Path(staging.name)
    try:
        with torch.no_grad():
            torch.onnx.export(
                trunk,
                torch.zeros(1, channels, args.size, width, dtype=torch.float16),
                str(tmp),
                input_names=["features"],
                output_names=["decoded"],
                dynamo=False,
                opset_version=18,
                do_constant_folding=True,
            )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
