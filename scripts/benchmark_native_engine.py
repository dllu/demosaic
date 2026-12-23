"""Build an FP16 static decoder engine and check complete-RAW output against FP32."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
from benchmark_sensor_backbones import WEIGHTS, digest
from export_native_trunk import graph_path, model_for_export

from demosaic.naf_engine import native_trunk_sources
from demosaic.precision import ieee_fp32
from demosaic.trt_inference import Engine
from demosaic.unified_backbone import DONORS


def load_engine(trt, family, height, width, checkpoint_sha):
    onnx = graph_path(family, height, width, checkpoint_sha)
    graph_hash = digest(onnx)
    plan = onnx.parent / f"{family}-{graph_hash[:16]}-{trt.__version__}.plan"
    logger = trt.Logger(trt.Logger.WARNING)
    if not plan.exists():
        builder = trt.Builder(logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flags)
        importer = trt.OnnxParser(network, logger)
        if not importer.parse_from_file(str(onnx)):
            raise RuntimeError([str(importer.get_error(i)) for i in range(importer.num_errors)])
        config = builder.create_builder_config()
        config.builder_optimization_level = 2
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 << 30)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise RuntimeError("Failed to build the native hidden trunk")
        tmp = plan.with_suffix(".tmp")
        tmp.write_bytes(bytes(engine))
        tmp.replace(plan)
        del importer, network, builder
    runner = Engine(
        trt.Runtime(logger),
        plan.read_bytes(),
        torch.device("cuda:0"),
        height,
        1,
        ("features",),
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
    a = parser.parse_args()
    if a.narrow_overlap and not (a.single_pass and a.size == 384):
        parser.error("The 32-pixel overlap trial requires one pass per 384-pixel tile")
    if a.single_pass and (a.size not in (384, 1024) or a.family != "nafnet" or not a.checkpoint):
        parser.error("Single pass requires a trained 384- or 1024-pixel NAFNet tile")
    size = a.size
    engines, bindings = {}, {}

    def decoded(x):
        h, w = x.shape[-2:]
        shape = f"{h}x{w}"
        if shape not in engines:
            if a.export_missing and not graph_path(a.family, h, w, checkpoint_sha).is_file():
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/export_native_trunk.py",
                        a.family,
                        "--size",
                        str(h),
                        "--width",
                        str(w),
                        *(["--checkpoint", str(a.checkpoint)] if a.checkpoint else []),
                    ],
                    check=True,
                )
            engines[shape], bindings[shape] = load_engine(trt, a.family, h, w, checkpoint_sha)
        return engines[shape](x.contiguous())[0]

    model, checkpoint_sha = model_for_export(a.family, a.checkpoint, "cuda")
    if a.single_pass:
        model.sensor_residual = model.patch_residual
    model.eval()
    original = model.backbone.forward
    colors = torch.tensor([[0, 1, 1, 2]], device="cuda")
    model.set_noise(0.00045, 4e-7)
    rows = []
    torch.manual_seed(318568)
    with torch.inference_mode(), ieee_fp32():
        for std in (0.01, 0.25, 0.6):
            raw = (torch.randn(1, 4, size // 2, size // 2, device="cuda") * std + 0.15).clamp(
                -0.025, 1
            )
            model.backbone.forward = original
            truth = model(raw, None, colors)
            measures = {}
            for kind in ("eager", "engine"):
                if kind == "engine":
                    model.backbone.forward = decoded
                times = []
                for _ in range(4):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    with torch.autocast("cuda", dtype=torch.float16):
                        y = model(raw, None, colors)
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
            rows.append(dict(input_std=std, **measures))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    record = (
        json.dumps(
            {
                **({"single_pass": True, "overlap": 128 if size == 1024 else 64} if a.single_pass else {}),
                **({"narrow_overlap": True, "overlap": 32} if a.narrow_overlap else {}),
                "family": a.family,
                "size": size,
                "donor": DONORS[a.family],
                "checkpoint_sha256": checkpoint_sha,
                "torch": torch.__version__,
                "trt": trt.__version__,
                "device": torch.cuda.get_device_name(),
                "trunk_sources": native_trunk_sources(model),
                "patch_engines": bindings,
                **(next(iter(bindings.values())) if len(bindings) == 1 else {}),
                "benchmark_sha256": digest(__file__),
                "policy": "FP32 sensor stem, registered ADC, FP16 hidden trunk, FP32 RGB skip and inverse",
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
                directory = root / "local-pass-32"
            directory.mkdir(exist_ok=True)
            entry = bindings[f"{size}x{size}"]
            name = f"{a.family}-{entry['graph_sha256'][:16]}-{trt.__version__}.plan"
            link = directory / name
            if not link.exists():
                link.hardlink_to(root / name)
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
