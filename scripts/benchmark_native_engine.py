"""Build a static decoder engine and check complete-RAW output against FP32."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
from benchmark_sensor_backbones import WEIGHTS, digest
from export_native_trunk import graph_path, model_for_export

from demosaic.naf_engine import (
    NARROW_SIZES,
    NativePatchEngines,
    narrow_directory,
    native_trunk_sources,
    trial_name,
)
from demosaic.precision import ieee_fp32
from demosaic.trt_inference import Engine
from demosaic.unified_backbone import DONORS


def load_engine(
    trt,
    family,
    height,
    width,
    checkpoint_sha,
    *,
    batch=1,
    level=2,
    inputs=("features",),
    fp8_graph=None,
):
    onnx = fp8_graph or graph_path(family, height, width, checkpoint_sha, batched=batch > 1)
    graph_hash = digest(onnx)
    folder = onnx.parent if level == 2 else onnx.parent / f"level-{level}"
    folder.mkdir(exist_ok=True)
    plan = folder / f"{family}-{graph_hash[:16]}-{trt.__version__}.plan"
    logger = trt.Logger(trt.Logger.WARNING)
    if not plan.exists():
        builder = trt.Builder(logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flags)
        importer = trt.OnnxParser(network, logger)
        if not importer.parse_from_file(str(onnx)):
            raise RuntimeError([str(importer.get_error(i)) for i in range(importer.num_errors)])
        config = builder.create_builder_config()
        if fp8_graph:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        config.builder_optimization_level = level
        if batch > 1:
            profile = builder.create_optimization_profile()
            for index in range(network.num_inputs):
                tensor = network.get_input(index)
                shape = tuple(tensor.shape)[1:]
                # TensorRT raises on invalid dimensions and returns None on success.
                profile.set_shape(tensor.name, (1, *shape), (4, *shape), (8, *shape))
            if config.add_optimization_profile(profile) < 0:
                raise ValueError("Rejected optimization profile")
        if level > 2:
            device = torch.cuda.get_device_name().replace(" ", "_")
            timing = onnx.parent.parent / f"{family}-{device}-{trt.__version__}-l{level}.cache"
            cache = config.create_timing_cache(timing.read_bytes() if timing.exists() else b"")
            if not config.set_timing_cache(cache, False):
                raise RuntimeError("Incompatible timing cache")
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 << 30)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise RuntimeError("Failed to build the native hidden trunk")
        if level > 2:
            tmp = timing.with_suffix(".tmp")
            tmp.write_bytes(bytes(config.get_timing_cache().serialize()))
            tmp.replace(timing)
        tmp = plan.with_suffix(".tmp")
        tmp.write_bytes(bytes(engine))
        tmp.replace(plan)
        del importer, network, builder
    runner = Engine(
        trt.Runtime(logger),
        plan.read_bytes(),
        torch.device("cuda:0"),
        height,
        batch,
        inputs,
        [("decoded", torch.float16)],
        input_dtype=torch.float16,
    )
    return runner, {"graph_sha256": graph_hash, "engine_sha256": digest(plan)}


def main():
    import tensorrt as trt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=WEIGHTS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--export-missing",
        action="store_true",
        help="Export each static hidden patch on CPU as its shape is encountered",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--narrow-overlap", action="store_true")
    parser.add_argument("--deep-fp8", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=(1, 4, 8), default=1)
    parser.add_argument("--builder-level", type=int, choices=(2, 4, 5), default=2)
    parser.add_argument("--trunk-replay", action="store_true")
    a = parser.parse_args()
    if a.deep_fp8 and not (a.narrow_overlap and a.size in (384, 416)):
        parser.error("Use --deep-fp8 with --single-pass --narrow-overlap at 384 or 416")
    trial = a.size == 512 or a.batch_size != 1 or a.builder_level != 2 or a.trunk_replay
    if trial and (not a.single_pass or a.narrow_overlap or a.size not in (384, 512)):
        parser.error("Batched trials require 384/64 or 512/64 one-pass inference")
    if a.narrow_overlap and not (a.single_pass and a.size in NARROW_SIZES):
        parser.error("The 32-pixel overlap trial requires one pass per local tile")
    if a.size in (416, 448) and not a.narrow_overlap:
        parser.error("416 and 448 px trials require --narrow-overlap")
    if a.single_pass and (
        a.size not in (*NARROW_SIZES, 512, 1024) or a.family != "nafnet" or not a.checkpoint
    ):
        parser.error("Single pass requires a trained NAFNet tile")
    size = a.size
    a.output.parent.mkdir(parents=True, exist_ok=True)
    engines, bindings = {}, {}
    fp8 = {}

    plans = {}
    dispatcher = NativePatchEngines(
        plans, torch.device("cuda:0"), batch=a.batch_size, replay=a.trunk_replay
    )

    def decoded(x, *condition):
        h, w = x.shape[-2:]
        shape = f"{h}x{w}"
        if shape not in engines:
            if (
                a.export_missing
                and not graph_path(
                    a.family, h, w, checkpoint_sha, batched=a.batch_size > 1
                ).is_file()
            ):
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/export_native_trunk.py",
                        a.family,
                        "--size",
                        str(h),
                        "--width",
                        str(w),
                        *(["--batched"] if a.batch_size > 1 else []),
                        *(["--checkpoint", str(a.checkpoint)] if a.checkpoint else []),
                    ],
                    check=True,
                )
            fp8_graph = None
            if a.deep_fp8:
                from native_fp8 import export, inspect_engine

                if fp8 or h != size or w != size:
                    raise ValueError("Expected one static FP8 graph")
                fp8_graph, data = export(a.checkpoint, size)
                fp8.update(data)
            engines[shape], bindings[shape] = load_engine(
                trt,
                a.family,
                h,
                w,
                checkpoint_sha,
                batch=a.batch_size,
                level=a.builder_level,
                inputs=inputs,
                fp8_graph=fp8_graph,
            )
            if a.deep_fp8:
                if bindings[shape]["graph_sha256"] != fp8["graph_sha256"]:
                    raise ValueError("FP8 graph changed during build")
                fp8.update(
                    inspect_engine(
                        trt, engines[shape].engine, a.output.with_suffix(".inspector.json")
                    )
                )
            plans[h, w] = engines[shape]
        return dispatcher(x, *condition)

    model, checkpoint_sha = model_for_export(a.family, a.checkpoint, "cuda")
    inputs = ("features", "condition") if hasattr(model, "sensor_film") else ("features",)
    if a.single_pass:
        model.sensor_residual = model.patch_residual
    model.eval()
    original = model.backbone.forward
    colors = torch.tensor([[0, 1, 1, 2]], device="cuda")
    model.set_noise(0.00045, 4e-7)
    rows = []
    singleton = 0.0
    optics = {}
    if trial or size in (416, 448):
        # Exercise both heads and the per-tile field. Cover the full batch
        # with different shifts so accidental reuse of item zero is visible.
        model.optical_sigma = [0.48, 0.44, 0.41]
        offsets = torch.tensor([0.25, -0.1, -0.3, 0.12], device="cuda").view(1, 4, 1, 1)
        factor = torch.linspace(1, -1, a.batch_size, device="cuda").view(-1, 1, 1, 1)
        optics["lens_offsets"] = (factor * offsets).expand(-1, -1, size, size).contiguous()
    torch.manual_seed(318568)
    with torch.inference_mode(), ieee_fp32():
        for std in (0.01, 0.25, 0.6):
            raw = (
                torch.randn(a.batch_size, 4, size // 2, size // 2, device="cuda") * std + 0.15
            ).clamp(-0.025, 1)
            model.backbone.forward = original
            truth = model(raw, None, colors, **optics)
            measures = {}
            for kind in ("eager", "engine"):
                if kind == "engine":
                    model.backbone.forward = decoded
                times = []
                for _ in range(4):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    with torch.autocast("cuda", dtype=torch.float16):
                        y = model(raw, None, colors, **optics)
                    torch.cuda.synchronize()
                    times.append((perf_counter() - start) * 1000)
                diff = y - truth
                if not diff.isfinite().all():
                    raise ValueError(f"Non-finite {kind} output at RAW std={std}")
                measures[kind] = {
                    "rms": float(diff.square().mean().sqrt()),
                    "max": float(diff.abs().max()),
                    "warmed_ms": times[1:],
                }
            if a.batch_size > 1:
                with torch.autocast("cuda", dtype=torch.float16):
                    one = model(raw[:1], None, colors, lens_offsets=optics["lens_offsets"][:1])
                if not one.isfinite().all():
                    raise ValueError("Non-finite singleton batch")
                singleton = max(singleton, float((one - truth[:1]).square().mean().sqrt()))
            rows.append(dict(input_std=std, **measures))
    record = (
        json.dumps(
            {
                **(
                    {"single_pass": True, "overlap": 128 if size == 1024 else 64}
                    if a.single_pass
                    else {}
                ),
                **({"narrow_overlap": True, "overlap": 32} if a.narrow_overlap else {}),
                "family": a.family,
                "size": size,
                "inputs": inputs,
                "batch_size": a.batch_size,
                "builder_level": a.builder_level,
                "trunk_replay": a.trunk_replay,
                **(
                    {
                        "sigma_rgb": model.optical_sigma,
                        "offsets": optics["lens_offsets"][:, :, 0, 0].tolist(),
                    }
                    if optics
                    else {}
                ),
                **({"profile": [1, 4, 8], "singleton_rms": singleton} if a.batch_size > 1 else {}),
                "donor": DONORS[a.family],
                "checkpoint_sha256": checkpoint_sha,
                "torch": torch.__version__,
                "trt": trt.__version__,
                "device": torch.cuda.get_device_name(),
                "trunk_sources": native_trunk_sources(model),
                "patch_engines": bindings,
                **(next(iter(bindings.values())) if len(bindings) == 1 else {}),
                "benchmark_sha256": digest(__file__),
                **({"deep_fp8": fp8} if fp8 else {}),
                "policy": "Directional deep 1x1 E4M3FN, remaining hidden trunk FP16, sensor and RGB FP32"
                if fp8
                else "FP32 sensor stem, registered ADC, FP16 hidden trunk, FP32 RGB skip and inverse",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    destinations = [a.output]
    if a.checkpoint and (size == 1024 or a.single_pass):
        root = graph_path(a.family, 384, 384, checkpoint_sha).parent
        if a.single_pass:
            directory = root / ("single-pass" if size == 1024 else "local-pass")
            if a.narrow_overlap:
                directory = root / narrow_directory(size, deep_fp8=a.deep_fp8)
            if trial:
                directory = root / trial_name(size, a.batch_size, a.builder_level, a.trunk_replay)
            directory.mkdir(exist_ok=True)
            entry = bindings[f"{size}x{size}"]
            name = f"{a.family}-{entry['graph_sha256'][:16]}-{trt.__version__}.plan"
            link = directory / name
            if not link.exists():
                source = root if a.builder_level == 2 else root / f"level-{a.builder_level}"
                link.hardlink_to(source / name)
            if digest(link) != entry["engine_sha256"]:
                raise ValueError("Cached single-pass plan differs")
            root = directory
        destinations.append(root / "benchmark.json")
    for destination in destinations:
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(record)
        tmp.replace(destination)


if __name__ == "__main__":
    main()
