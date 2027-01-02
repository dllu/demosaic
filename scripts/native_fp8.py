"""Explicit E4M3FN experiment on Directional's deep pointwise convolutions only."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from benchmark_sensor_backbones import digest
from bind_native_backbone_endpoint import publish
from export_native_trunk import graph_path
from nafnet_continuation_data import read
from probe_nafnet_e4m3 import calibrate, deep_layers

from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified


def insert_qdq(model, maxima):
    """Quantize both Conv inputs with symmetric scalar scales. Keep FP16 bias and output."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if [(i.domain, i.version) for i in model.opset_import] != [("", 18)]:
        raise ValueError("Expected the static opset 18 trunk")
    model = onnx.version_converter.convert_version(model, 19)
    model.ir_version = max(model.ir_version, 9)
    graph = model.graph
    initializers = {v.name: v for v in graph.initializer}
    zero = "e4m3_zero"
    graph.initializer.append(
        helper.make_tensor(zero, TensorProto.FLOAT8E4M3FN, [], b"\x00", raw=True)
    )
    nodes = []
    scales = {}
    for node in graph.node:
        if node.op_type == "Conv":
            weight = node.input[1]
            layer = "backbone." + weight.removesuffix(".weight")
            if layer in maxima:
                params = numpy_helper.to_array(initializers[weight])
                if layer in scales or params.shape[2:] != (1, 1) or params.dtype != np.float16:
                    raise ValueError(f"Unexpected pointwise weights for {layer}")
                scales[layer] = {}
                for index, (kind, peak) in enumerate(
                    (("input", maxima[layer]), ("weight", abs(params).max()))
                ):
                    prefix = layer + "/" + kind
                    scale = np.asarray(float(peak) / 448, dtype=np.float16)
                    if not 0 < scale < float("inf"):
                        raise ValueError(f"Invalid E4M3 scale for {prefix}")
                    scales[layer][kind] = float(scale)
                    name = prefix + "_scale"
                    graph.initializer.append(numpy_helper.from_array(scale, name))
                    x = node.input[index]
                    for op in ("QuantizeLinear", "DequantizeLinear"):
                        y = prefix + "/" + op
                        nodes.append(helper.make_node(op, [x, name, zero], [y], name=y))
                        x = y
                    node.input[index] = x
        nodes.append(node)
    if not scales or scales.keys() != maxima.keys():
        raise ValueError("Calibration and exported convolutions differ")
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    return model, scales


def export(checkpoint, size):
    import onnx

    sha = digest(checkpoint)
    from safetensors import safe_open

    cfg = read(Path("configs/nafnet-detail.json"))
    with safe_open(checkpoint, framework="np") as handle:
        metadata = handle.metadata()
    if sha != cfg["selective"]["teacher_sha256"]:
        # Only source-bound full-depth research EMAs can use this path.
        recipe_file = checkpoint.parent / "recipe.json"
        recipe = read(recipe_file)
        if (
            digest(recipe_file) != metadata.get("recipe")
            or recipe["stage"] not in cfg["recovery_trials"]
            or recipe["teacher_sha256"] != cfg["selective"]["teacher_sha256"]
            or metadata.get("weights") != "EMA"
            or sum(map(len, recipe["student_blocks"])) != 36
        ):
            raise ValueError("Unverified full-depth FP8 experiment")
    original = graph_path("nafnet", size, size, sha)
    identity = {
        "checkpoint": sha,
        "tile": size,
        "base_graph": digest(original),
        "onnx": onnx.__version__,
        "sources": {
            p: digest(Path(__file__).with_name(p))
            for p in ("native_fp8.py", "probe_nafnet_e4m3.py", "benchmark_nafnet_pilot.py")
        },
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = original.with_suffix(f".e4m3-{key[:16]}.onnx")
    receipt = path.with_suffix(".json")
    if receipt.exists():
        data = read(receipt)
        if data["identity"] == identity and data["graph_sha256"] == digest(path):
            return path, data
    torch.set_num_threads(3)
    with torch.inference_mode(), ieee_fp32():
        model = load_unified(checkpoint, sha, device="cpu")[0]
        layers = deep_layers(model)
        if len(layers) != 88:
            raise ValueError("Unexpected Directional depth")
        model.sensor_residual = model.patch_residual
        qat = "native_qat_peaks" in metadata
        maxima = (
            json.loads(metadata["native_qat_peaks"])
            if qat
            else calibrate(model, layers, stress=True)
        )
    del layers, model
    graph, scales = insert_qdq(onnx.load(original), maxima)
    tmp = path.with_suffix(".tmp")
    onnx.save(graph, tmp)
    tmp.replace(path)
    data = {
        "identity": identity,
        "graph_sha256": digest(path),
        "calibration": "Frozen training activation peaks"
        if qat
        else "Synthetic fine, repeat, chart and optical 128 px and clipped noise 384 px (seed 772122), CPU FP32",
        "format": "E4M3FN",
        "scales": scales,
    }
    publish(receipt, data)
    return path, data


def fp8_tactics(layers):
    """Count compute layers with FP8 operands or tactics, excluding conversion-only layers."""
    found = []
    for row in layers:
        kind = row.get("LayerType", "")
        tactic = row.get("TacticName", "")
        if re.search("reformat|quantiz|shuffle|copy|cast", kind, re.IGNORECASE):
            continue
        if not re.search(
            "correlation|convolution|gemm|matmul|matrixmultiply|xmma|conv1x1",
            f"{kind} {tactic}",
            re.IGNORECASE,
        ):
            continue
        if re.search("fp8|e4m3|f8e4m3", f"{row.get('Inputs', [])} {tactic}", re.IGNORECASE):
            found.append({"name": row["Name"], "type": kind, "tactic": tactic})
    return found


def inspect_engine(trt, engine, path):
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    path.write_text(info)
    layers = json.loads(info)["Layers"]
    selected = fp8_tactics(layers)
    if not selected:
        raise ValueError(f"No FP8 compute layers verified. Inspect {path}")
    return {"inspector_sha256": digest(path), "layers": len(layers), "fp8_compute": selected}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--size", type=int, choices=(384, 416), required=True)
    args = p.parse_args()
    print(export(args.checkpoint, args.size)[0])
