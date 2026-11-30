"""Optional single TensorRT engine for the complete packed tile with FP32 sensor math."""

import hashlib
import json
import os
from pathlib import Path
from threading import Lock

import torch
from torch import nn

from .safety import writable_path


class TileExport(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, raw, variance, colors, wb, matrix, shot, read, embedding):
        return self.module(raw, variance, colors, wb, matrix, shot, read, embedding)


class PackedEngine:
    def __init__(self, engine, runtime, logger, tile, batch):
        self.engine, self.runtime, self.logger = engine, runtime, logger
        self.tile, self.batch = tile, batch
        # ONNX drops the external variance map when the model estimates it from neighbors.
        self.bindings = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
        expected = set(INPUTS) | {"rgb"}
        if self.bindings not in (expected, expected - {"variance"}):
            raise ValueError(f"Unexpected packed TensorRT bindings: {sorted(self.bindings)}")
        self.contexts = {}
        self.lock = Lock()

    def __call__(self, raw, variance, colors, wb, matrix, shot, read, embedding):
        stream = torch.cuda.current_stream(raw.device)
        key = stream.cuda_stream
        with self.lock:
            if key not in self.contexts:
                self.contexts[key] = self.engine.create_execution_context()
            context = self.contexts[key]
            inputs = [
                raw,
                variance,
                colors.int(),
                wb,
                matrix,
                torch.as_tensor(shot, dtype=torch.float32, device=raw.device)
                .reshape(-1, 1, 1, 1)
                .expand(len(raw), 1, 1, 1),
                torch.as_tensor(read, dtype=torch.float32, device=raw.device)
                .reshape(-1, 1, 1, 1)
                .expand(len(raw), 1, 1, 1),
                embedding.float().expand(len(raw), -1, -1, -1),
            ]
            output = torch.empty(len(raw), 3, self.tile, self.tile, device=raw.device)
            tensors = [x.contiguous() for x in inputs] + [output]
            for name, value in zip(INPUTS + ["rgb"], tensors, strict=True):
                if name not in self.bindings:
                    continue
                if not context.set_tensor_address(name, value.data_ptr()):
                    raise RuntimeError(f"Cannot bind packed engine tensor {name}")
                value.record_stream(stream)
            if not context.execute_async_v3(key):
                raise RuntimeError("Packed TensorRT execution failed")
            return output


INPUTS = ["raw", "variance", "colors", "wb", "matrix", "shot", "read", "embedding"]


def prepare_packed_engine(model, checkpoint, cache, tile, batch, precision):
    import fcntl
    import tempfile

    import tensorrt as trt

    from . import cfa, prior, unfolded

    if next(model.parameters()).device.type != "cuda" or precision != "float16":
        raise ValueError("Packed engine requires CUDA FP16")
    device = next(model.parameters()).device
    key = {
        "checkpoint": checkpoint["loaded_sha256"],
        "tile": tile,
        "batch": batch,
        "trt": trt.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "code": [
            hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, unfolded.__file__, cfa.__file__, prior.__file__)
        ],
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    directory = writable_path(Path(cache) / digest)
    directory.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    plan = directory / "packed.plan"
    sig = directory / "packed.json"
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = plan.read_bytes() if plan.exists() else None
        if (
            data is None
            or not sig.exists()
            or json.loads(sig.read_text())["sha256"] != hashlib.sha256(data).hexdigest()
        ):
            wrapper = TileExport(model.unfolded).eval()
            h = tile // 2
            raw = torch.ones(batch, 4, h, h, device=device)
            args = (
                raw,
                raw * 0.001,
                torch.tensor([[0, 1, 1, 2]], device=device, dtype=torch.int32).expand(batch, -1),
                torch.ones(batch, 3, device=device),
                torch.eye(3, device=device)[None].expand(batch, -1, -1),
                torch.ones(batch, 1, 1, 1, device=device) * 0.001,
                torch.ones(batch, 1, 1, 1, device=device) * 1e-6,
                torch.ones(batch, 32, 1, 1, device=device),
            )
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                onnx = Path(scratch) / "tile.onnx"
                with torch.no_grad(), torch.autocast("cuda", torch.float16, cache_enabled=False):
                    torch.onnx.export(
                        wrapper,
                        args,
                        onnx,
                        opset_version=19,
                        dynamo=False,
                        input_names=INPUTS,
                        output_names=["rgb"],
                        do_constant_folding=True,
                    )
                builder = trt.Builder(logger)
                network = builder.create_network()
                parser = trt.OnnxParser(network, logger)
                if not parser.parse_from_file(str(onnx)):
                    raise ValueError(
                        "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                    )
                opts = builder.create_builder_config()
                opts.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
                opts.clear_flag(trt.BuilderFlag.TF32)
                opts.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
                opts.builder_optimization_level = 3
                blob = builder.build_serialized_network(network, opts)
                if blob is None:
                    raise RuntimeError("Cannot compile packed engine")
                data = bytes(blob)
                part = Path(scratch) / plan.name
                part.write_bytes(data)
                os.replace(part, plan)
                part = Path(scratch) / sig.name
                part.write_text(
                    json.dumps({"sha256": hashlib.sha256(data).hexdigest(), "key": key}, indent=2)
                )
                os.replace(part, sig)
    engine = runtime.deserialize_cuda_engine(data)
    if engine is None:
        raise RuntimeError("Invalid packed TensorRT plan")
    model.packed_engine = PackedEngine(engine, runtime, logger, tile, batch)
    return json.loads(sig.read_text())
