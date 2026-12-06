"""Load a validated, fixed-shape unified TensorRT backbone from its export directory."""

import hashlib
import importlib.util
import json
import math

import torch

from .trt_inference import Engine


def load_naf_engine(directory, model, state, policy):
    import tensorrt as trt

    from .unified_frame import FrameUnifiedGAT, WindowAttention
    from .unified_naf import SensorNAF

    if policy["device"] != "cuda":
        raise ValueError("A unified TensorRT engine requires CUDA")
    frame = isinstance(model, FrameUnifiedGAT) and isinstance(
        model.backbone.m_body._modules.get("nonlocal"), WindowAttention
    )
    if not (frame or isinstance(model, SensorNAF)):
        raise ValueError("TensorRT export requires a sensor NAF or sensor-frame attention backbone")
    report = json.loads((directory / "benchmark.json").read_text())
    runtime_device = torch.device("cuda", torch.cuda.current_device())
    tile = report["tile"]
    if not isinstance(tile, int) or tile < 128 or tile % 64:
        raise ValueError("Invalid tile size for the static attention engine")
    if frame:
        inputs = ["features"]
        if hasattr(model.backbone, "optical_conditioning"):
            inputs.append("optics")
        if hasattr(model.backbone, "optical_decoder"):
            inputs.append("decoder_psf")
            if report.get("inputs") != inputs:
                raise ValueError("The engine must include the calibrated decoder PSF input")
        comparisons = report.get("comparisons", [])
        # Bind the numerical check to the actual mixed-precision PyTorch trunk.
        valid = len(comparisons) >= 3 and all(
            math.isfinite(v["native_rms"])
            and v["native_rms"] > 0
            and 0 <= v["rms_trt"] / v["native_rms"] < 0.0035
            for v in comparisons
        )
    else:
        valid = report.get("finite", False)
    blob = (directory / ("hidden.plan" if frame else "neural.plan")).read_bytes()
    if (
        report["checkpoint"] != state["loaded_sha256"]
        or report["architecture"] != type(model).__name__
        or report["engine_sha256"] != hashlib.sha256(blob).hexdigest()
        or report["device"] != torch.cuda.get_device_name(runtime_device)
        or report["trt_version"] != trt.__version__
        or not valid
    ):
        raise ValueError(
            "TensorRT export differs from its checkpoint, runtime or validation record"
        )
    rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    model.neural_engine = Engine(
        rt,
        blob,
        runtime_device,
        tile,
        1,
        tuple(inputs) if frame else ("sites", "bands", "metadata"),
        [("hidden" if frame else "prediction", torch.float16)],
        input_dtype=torch.float16,
    )
    if frame:
        model.backbone.hidden_engine = model.neural_engine
        coordinates = getattr(model, "spectral_coordinates", None)
        if coordinates is not None:
            coordinates.fast_overlap = importlib.util.find_spec("triton") is not None
            coordinates.sparse_overlap = coordinates.fast_overlap and getattr(
                coordinates, "directional_support", False
            )
    model.trt_stream = torch.cuda.Stream(device=runtime_device)
    policy.update(tile=tile, overlap=64, batch_size=1)
    return report["engine_sha256"]
