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

from demosaic.backbones.native_nafnet import LocalMean
from demosaic.naf_engine import native_trunk_sources
from demosaic.unified_inference import load_unified


def graph_path(family, height, width, checkpoint_sha=None, *, batched=False):
    shape = str(height) if height == width else f"{height}x{width}"
    directory = ROOT / "trt"
    if checkpoint_sha:
        directory /= checkpoint_sha
        sources = {
            **native_trunk_sources(),
            "sensor_architecture": digest(
                Path(__file__).resolve().parents[1] / "src/demosaic/sensor_architecture.py"
            ),
            "native_warm": digest(
                Path(__file__).resolve().parents[1] / "src/demosaic/backbones/native_warm.py"
            ),
            "exporter": digest(__file__),
            "torch": str(torch.__version__),
        }
        identity = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        shape += f"-{identity[:16]}"
    return directory / f"{family}-{shape}{'-dynamic' if batched else ''}.onnx"


def model_for_export(family, checkpoint, device):
    if checkpoint is None:
        return initialize(family, device=device)[0], None
    with safe_open(checkpoint, framework="pt") as handle:
        if handle.metadata().get("backbone") != family:
            raise ValueError("Checkpoint and requested backbone differ")
    sha = digest(checkpoint)
    return load_unified(checkpoint, sha, device=device)[0], sha


class _TrailingAveragePool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kh, kw, pad_h, pad_w):
        return torch.nn.functional.avg_pool2d(x, (kh, kw), ceil_mode=True, count_include_pad=False)

    @staticmethod
    def symbolic(graph, x, kh, kw, pad_h, pad_w):
        return graph.op(
            "AveragePool",
            x,
            kernel_shape_i=[kh, kw],
            strides_i=[kh, kw],
            pads_i=[0, 0, pad_h, pad_w],
            count_include_pad_i=0,
            ceil_mode_i=0,
        )


class StaticLocalMean(LocalMean):
    def forward(self, x):
        # Express the last partial window explicitly so its divisor is the valid area.
        h, w = map(int, x.shape[-2:])
        kh, kw = min(h, self.window), min(w, self.window)
        return _TrailingAveragePool.apply(x, kh, kw, -h % kh, -w % kw)


def prepare_static_onnx(trunk):
    for name, layer in list(trunk.named_modules()):
        if isinstance(layer, LocalMean):
            trunk.set_submodule(name, StaticLocalMean(layer.window))
    torch.onnx.register_custom_op_symbolic("aten::asinh", lambda graph, x: graph.op("Asinh", x), 18)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=WEIGHTS)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Export this trained EMA in its own content-addressed directory",
    )
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--batched", action="store_true")
    p.add_argument(
        "--width", type=int, help="Rectangular hidden patch width, default equal to height"
    )
    args = p.parse_args()
    width = args.size if args.width is None else args.width
    partial = (
        args.size == width == 416 and args.family == "nafnet" and args.checkpoint and not args.batched
    )
    if not partial and any(v % 64 or v <= 0 for v in (args.size, width)):
        p.error("Use a positive multiple of 64 or the static 416 px NAFNet trial")
    torch.set_num_threads(2)
    model, checkpoint_sha = model_for_export(args.family, args.checkpoint, "cpu")
    # FP32 measurement embed / RGB projection sit outside this engine.
    trunk = copy.deepcopy(model.backbone).eval().half()
    prepare_static_onnx(trunk)
    channels = model.stem.out_channels
    path = graph_path(args.family, args.size, width, checkpoint_sha, batched=args.batched)
    inputs = {"features": torch.zeros(1, channels, args.size, width, dtype=torch.float16)}
    if hasattr(model, "sensor_film"):
        inputs["condition"] = torch.zeros(1, 64, dtype=torch.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".onnx", delete=False) as staging:
        tmp = Path(staging.name)
    try:
        with torch.no_grad():
            torch.onnx.export(
                trunk,
                tuple(inputs.values()),
                str(tmp),
                input_names=list(inputs),
                output_names=["decoded"],
                dynamic_axes={k: {0: "batch"} for k in (*inputs, "decoded")}
                if args.batched
                else None,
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
