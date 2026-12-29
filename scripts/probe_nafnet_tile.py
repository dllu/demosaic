"""Check a full sensor tile, including moving lens fields, outside the training queue."""

import argparse
import json
import time
from pathlib import Path

import torch
from benchmark_sensor_backbones import digest

from demosaic.cfa import color_indices
from demosaic.naf_engine import load_naf_engine
from demosaic.precision import amp_context
from demosaic.tile_graph import NativeOpticalReplay, TileGraph
from demosaic.unified_inference import load_unified


@torch.inference_mode()
def probe(args):
    device = "cpu" if args.cpu else "cuda"
    sha = digest(args.checkpoint)
    model, state, policy = load_unified(args.checkpoint, sha, device=device)
    engine = None
    if args.engine_dir:
        engine = load_naf_engine(args.engine_dir, model, state, policy)
        if model.neural_engine.replay or policy["tile"] != 384:
            raise ValueError("Expected a 384 px engine without nested capture")
    size = 64 if args.cpu else 384
    model.set_noise(0.00128, 6.5536e-6)
    colors = color_indices("GBRG", device=device)[None]
    wb = torch.tensor([[1.6, 1.0, 1.9]], device=device)
    matrix = torch.eye(3, device=device)[None]
    sigma = torch.tensor([[0.3, 0.25, 0.4]], device=device)
    cutoff = torch.tensor([0.999, 0.998, 0.997, 0.996], device=device).view(1, 4, 1, 1)
    model.optical_sigma = sigma
    model.saturation_cutoff = cutoff
    rng = torch.Generator(device=device).manual_seed(71324)
    raw = torch.rand(1, 4, size // 2, size // 2, device=device, generator=rng).contiguous(
        memory_format=torch.channels_last
    )
    axis = torch.linspace(-1.0, 1.0, size, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    flow = torch.stack((x, y, -x, -y))[None] * 0.7
    cases = [(raw, flow), (raw, -flow), (raw * 0.01, flow)]

    def predict(samples, offsets):
        return model(
            samples,
            None,
            colors,
            wb,
            matrix,
            lens_offsets=offsets,
            blur_sigma=sigma,
            saturation_cutoff=cutoff,
        )

    def sync():
        if not args.cpu:
            torch.cuda.synchronize()

    def time_tiles(fn):
        if not args.repeats:
            return None
        sync()
        start = time.monotonic()
        for i in range(args.repeats):
            fn(*cases[i % len(cases)])
        sync()
        return (time.monotonic() - start) / args.repeats

    with amp_context(device, dtype=policy["precision"]):
        refs = [predict(*inputs).clone() for inputs in cases]
        if torch.equal(refs[0], refs[1]):
            raise ValueError("Optical probe was ineffective")
        baseline = time_tiles(predict)
        run = predict
        prepared = refs
        if args.compile_heads:
            # Keep TensorRT and its mutable execution context outside Dynamo.
            model.sensor_residual = torch.compiler.disable(model.sensor_residual)
            run = torch.compile(predict, dynamic=False, backend="eager" if args.cpu else "inductor")
            prepared = [run(*inputs).clone() for inputs in cases]
        if args.graph:
            if args.compile_heads:
                run = TileGraph(run, cases[0])
            else:
                replay = NativeOpticalReplay(model)

                def run(samples, offsets):
                    return replay(samples, None, colors, wb, matrix, lens_offsets=offsets)

                run(*cases[0])
        actual = [run(*inputs).clone() for inputs in cases]
        if not torch.equal(actual[0], run(*cases[0])):
            raise ValueError("Repeated tile changed after intervening inputs")
        errors = []
        for ref, before, result in zip(refs, prepared, actual, strict=True):
            diff = result - ref
            errors.append(
                {
                    "max_abs": float(diff.abs().amax()),
                    "rms": float(diff.square().mean().sqrt()),
                    "replay_max": float((result - before).abs().amax()),
                }
            )
        passed = all(
            e["rms"] <= 1e-4 and e["max_abs"] <= 0.005 and e["replay_max"] == 0 for e in errors
        )
        seconds = time_tiles(run) if passed else None
    return {
        "checkpoint": sha,
        "engine_sha256": engine,
        "source_sha256": digest(__file__),
        "torch": str(torch.__version__),
        "device": device,
        "pixels": size,
        "compiled": args.compile_heads,
        "graph": args.graph,
        "passed": passed,
        "errors": errors,
        "repetitions": args.repeats,
        "baseline_s": baseline,
        "variant_s": seconds,
        "scope": "Synthetic tile parity. Optional warmed times exclude lens map construction, I/O, compilation and blending.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine-dir", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--compile-heads", action="store_true")
    p.add_argument("--repeats", type=int, default=0)
    a = p.parse_args()
    if a.cpu and (a.engine_dir or a.graph) or a.repeats < 0:
        p.error("TensorRT and graph capture require CUDA. Use nonnegative repeats.")
    if a.graph and not a.compile_heads and not a.engine_dir:
        p.error("Full optical replay requires a one-pass TensorRT engine")
    if a.cpu:
        data = probe(a)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            data = probe(a)
    a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data)
    if not data["passed"]:
        raise SystemExit("Tile mismatch, variant is ineligible for timing")
