"""Export a static hidden trunk for the GB10 deployment benchmark."""

import argparse
import copy

import torch
from benchmark_sensor_backbones import ROOT, WEIGHTS, initialize


def graph_path(family, height, width):
    shape = str(height) if height == width else f"{height}x{width}"
    return ROOT / "trt" / f"{family}-{shape}.onnx"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=WEIGHTS)
    p.add_argument("--size", type=int, default=384)
    p.add_argument(
        "--width", type=int, help="Rectangular hidden patch width, default equal to height"
    )
    args = p.parse_args()
    width = args.size if args.width is None else args.width
    if any(v % 64 or v <= 0 for v in (args.size, width)):
        p.error("Use a positive multiple of 64")
    torch.set_num_threads(2)
    model, _ = initialize(args.family, device="cpu")
    # FP32 measurement embed / RGB projection sit outside this engine.
    trunk = copy.deepcopy(model.backbone).eval().half()
    channels = model.stem.out_channels
    path = graph_path(args.family, args.size, width)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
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
    print(path, flush=True)


if __name__ == "__main__":
    main()
