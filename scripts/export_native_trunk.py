"""Export a static hidden trunk for the GB10 deployment benchmark."""

import argparse
import copy

import torch
from benchmark_sensor_backbones import ROOT, WEIGHTS, initialize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=WEIGHTS)
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()
    if args.size % 64 or args.size <= 0:
        p.error("Use a positive multiple of 64")
    torch.set_num_threads(2)
    model, _ = initialize(args.family, device="cpu")
    # FP32 measurement embed / RGB projection sit outside this engine.
    trunk = copy.deepcopy(model.backbone).eval().half()
    width = model.stem.out_channels
    path = ROOT / "trt" / f"{args.family}-{args.size}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with torch.no_grad():
        torch.onnx.export(
            trunk,
            torch.zeros(1, width, args.size, args.size, dtype=torch.float16),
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
