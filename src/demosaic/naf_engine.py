"""Load a validated, fixed-shape unified TensorRT backbone from its export directory."""

import hashlib
import importlib.util
import json
import math
import threading
from pathlib import Path

import torch

from .trt_inference import Engine


def native_trunk_sources(model=None):
    root = Path(__file__).parent
    names = (
        "unified_backbone.py",
        "backbones/restormer.py",
        "backbones/native_nafnet.py",
        "backbones/native_nafx.py",
    )
    if model is not None and getattr(model, "custom_native_trunk", False):
        names += ("backbones/native_warm.py",)
    if model is not None and hasattr(model, "sensor_spec"):
        names += ("sensor_architecture.py",)
    if model is not None and hasattr(model, "tile_context"):
        names += ("naf_context.py",)
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


NARROW_SIZES = (384, 416, 448)


def narrow_directory(size, *, deep_fp8=False):
    if size not in NARROW_SIZES:
        raise ValueError("Unsupported tile for 32 px overlap")
    if deep_fp8 and size not in (384, 416):
        raise ValueError("Deep FP8 has matched 384 and 416 px controls only")
    name = "local-pass-32" if size == 384 else f"local-pass-{size}-32"
    return name + "-e4m3" if deep_fp8 else name


def trial_name(size, batch, level, replay):
    return f"trial-{size}-b{batch}-l{level}" + ("-graph" if replay else "")


class NativePatchEngines:
    """Dispatch the four native patch shapes used by a 1024-pixel sensor tile."""

    tile, batch_size = 1024, 1

    def __init__(self, plans, device, *, batch=1, replay=False):
        self.plans, self.device = plans, device
        self.batch_size = batch
        self.replay = replay
        self.local = threading.local()

    @property
    def tiles(self):
        if self.replay:
            return getattr(self.local, "tiles", 0)
        return sum(plan.tiles for plan in self.plans.values())

    def accepts(self, x):
        return (
            x.shape[-2:] in self.plans
            and 1 <= len(x) <= self.batch_size
            and x.device == self.device
            and x.dtype == torch.float16
            and torch.is_inference_mode_enabled()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
        )

    def __call__(self, x, *condition):
        plan = self.plans[x.shape[-2:]]
        if not self.replay:
            return plan(x, *condition)[0]
        # Capture the layout conversion and TRT enqueue once per stream and
        # batch shape. The RGB projection consumes this scratch on that same
        # stream before it can be reused. No shared output in generic Engine.
        from .tile_graph import TileGraph

        if not hasattr(self.local, "graphs"):
            self.local.graphs = {}
        key = (torch.cuda.current_stream(self.device).cuda_stream, tuple(x.shape))
        inputs = (x, *condition)
        if key not in self.local.graphs:
            self.local.graphs[key] = TileGraph(lambda *args: plan(*args)[0], inputs)
        result = self.local.graphs[key](*inputs)
        self.local.tiles = self.tiles + len(x)
        return result


def native_precision_ok(report, *, fp8_benchmark=False):
    """Keep the normal 0.001 limit. Only allow the named FP8 stress trial by opt-in."""
    if ("deep_fp8" in report) != fp8_benchmark:
        return False
    limits = {0.01: 0.001, 0.25: 0.003, 0.6: 0.006}
    return sorted(r["input_std"] for r in report["rows"]) == sorted(limits) and all(
        0 <= r["engine"]["rms"] <= (limits[r["input_std"]] if fp8_benchmark else 0.001)
        for r in report["rows"]
    )


def load_native_patch_engines(directory, model, state, policy, trt, *, fp8_benchmark=False):
    from .unified_backbone import DONORS

    record = (directory / "benchmark.json").read_bytes()
    report = json.loads(record)
    device = torch.device("cuda", torch.cuda.current_device())
    single = report.get("single_pass") is True
    narrow = report.get("narrow_overlap") is True
    size = report["size"]
    batch = report.get("batch_size", 1)
    level = report.get("builder_level", 2)
    replay = report.get("trunk_replay", False)
    if "deep_fp8" in report:
        experiment = report["deep_fp8"]
        if not (
            narrow
            and not replay
            and batch == 1
            and level == 2
            and size in (384, 416)
            and experiment["identity"]["checkpoint"] == state["loaded_sha256"]
            and experiment["identity"]["tile"] == size
            and experiment["format"] == "E4M3FN"
            and len(experiment["scales"]) == 88
            and experiment["graph_sha256"]
            == report["patch_engines"][f"{size}x{size}"]["graph_sha256"]
            and experiment["fp8_compute"]
        ):
            raise ValueError("Unverified FP8 engine")
    trial = batch != 1 or size == 512 or replay or level != 2
    inputs = ("features", "condition") if hasattr(model, "sensor_film") else ("features",)
    shapes = [(size, size)] if single else [(h, w) for h in (320, 384) for w in (320, 384)]
    if not (
        (size == 1024 or (single and size in (384, 512)) or (narrow and model.family == "nafnet"))
        and batch in (1, 4, 8)
        and level in (2, 4, 5)
        and isinstance(replay, bool)
        and (
            not trial or (single and not narrow and size in (384, 512) and model.family == "nafnet")
        )
        and tuple(report.get("inputs", ["features"])) == inputs
        and (
            batch == 1
            or (
                report.get("profile") == [1, 4, 8] and 0 <= report.get("singleton_rms", -1) <= 0.001
            )
        )
        and (not narrow or (single and size in NARROW_SIZES))
        and (not single or report["overlap"] == (32 if narrow else 128 if size == 1024 else 64))
        and report["checkpoint_sha256"] == state["loaded_sha256"]
        and report["family"] == model.family
        and report["donor"] == DONORS[model.family]
        and report["device"] == torch.cuda.get_device_name(device)
        and report["trt"] == trt.__version__
        and report["torch"] == str(torch.__version__)
        and report["trunk_sources"] == native_trunk_sources(model)
        and set(report["patch_engines"]) == {f"{h}x{w}" for h, w in shapes}
        and native_precision_ok(report, fp8_benchmark=fp8_benchmark)
    ):
        raise ValueError("Native TensorRT plans differ from the checked EMA, precision or runtime")
    rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    plans = {}
    for h, w in shapes:
        binding = report["patch_engines"][f"{h}x{w}"]
        graph_hash = binding["graph_sha256"]
        if len(graph_hash) != 64 or any(c not in "0123456789abcdef" for c in graph_hash):
            raise ValueError("Invalid native ONNX digest")
        filename = f"{model.family}-{graph_hash[:16]}-{trt.__version__}.plan"
        blob = (directory / filename).read_bytes()
        if hashlib.sha256(blob).hexdigest() != binding["engine_sha256"]:
            raise ValueError(f"Native engine changed: {filename}")
        plans[h, w] = Engine(
            rt,
            blob,
            device,
            h,
            batch,
            inputs,
            [("decoded", torch.float16)],
            input_dtype=torch.float16,
        )
    model.neural_engine = NativePatchEngines(plans, device, batch=batch, replay=replay)
    model.trt_stream = torch.cuda.Stream(device=device)
    if single:
        # One local-attention pass per sensor tile. Bind this only to an explicit
        # one-pass engine, never to the standard bounded-context policy.
        model.sensor_residual = model.patch_residual
        model.neural_engine.tile = size
        model.native_tile_alignment = report["overlap"]
        policy.update(tile=size, overlap=report["overlap"], batch_size=batch, feather_overlap=True)
    else:
        policy.update(tile=1024, overlap=64, batch_size=1)
    return hashlib.sha256(record).hexdigest()


def load_naf_engine(directory, model, state, policy, *, fp8_benchmark=False):
    import tensorrt as trt

    from .unified_backbone import NativeSensorBackbone
    from .unified_frame import FrameUnifiedGAT, WindowAttention
    from .unified_naf import SensorNAF

    if policy["device"] != "cuda":
        raise ValueError("A unified TensorRT engine requires CUDA")
    if isinstance(model, NativeSensorBackbone):
        return load_native_patch_engines(
            directory, model, state, policy, trt, fp8_benchmark=fp8_benchmark
        )
    if fp8_benchmark:
        raise ValueError("Expected an experimental native FP8 trunk")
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
