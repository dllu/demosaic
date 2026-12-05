"""Load a validated, fixed-shape sensor NAF TensorRT backbone from its export directory."""

import hashlib
import json

import torch

from .trt_inference import Engine


def load_naf_engine(directory, model, state, policy):
    import tensorrt as trt

    from .unified_naf import SensorNAF

    if not isinstance(model, SensorNAF) or policy["device"] != "cuda":
        raise ValueError("A CUDA sensor NAF checkpoint is required for this TensorRT engine")
    report = json.loads((directory / "benchmark.json").read_text())
    runtime_device = torch.device("cuda", torch.cuda.current_device())
    blob = (directory / "neural.plan").read_bytes()
    if (
        report["checkpoint"] != state["loaded_sha256"]
        or report["architecture"] != type(model).__name__
        or report["engine_sha256"] != hashlib.sha256(blob).hexdigest()
        or report["device"] != torch.cuda.get_device_name(runtime_device)
        or report["trt_version"] != trt.__version__
        or not report["finite"]
    ):
        raise ValueError(
            "TensorRT export differs from its checkpoint, runtime or validation record"
        )
    tile = report["tile"]
    rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    model.neural_engine = Engine(
        rt,
        blob,
        runtime_device,
        tile,
        1,
        ("sites", "bands", "metadata"),
        [("prediction", torch.float16)],
        input_dtype=torch.float16,
    )
    model.trt_stream = torch.cuda.Stream(device=runtime_device)
    policy.update(tile=tile, overlap=64, batch_size=1)
    return report["engine_sha256"]
