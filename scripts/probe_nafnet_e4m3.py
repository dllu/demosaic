"""CPU sensitivity screen of deep NAFNet pointwise convolutions on 16 held-out photos."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from benchmark_nafnet_pilot import batch
from benchmark_sensor_backbones import digest
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch
from preview_native_backbone import selected_records
from train_nafnet_continuation import predict

from demosaic.backbones.native_nafnet import NAFBlock
from demosaic.precision import ieee_fp32
from demosaic.unfolded import scaled_e4m3
from demosaic.unified_inference import load_unified


def deep_layers(model):
    layers = {}
    for name, block in model.named_modules():
        if isinstance(block, NAFBlock) and block.conv1.in_channels >= 512:
            for key in ("conv1", "conv3", "conv4", "conv5"):
                layers[name + "." + key] = getattr(block, key)
    if not layers:
        raise ValueError("No deep channel-mixing convolutions")
    return layers


def calibrate(model, layers, *, stress=False):
    maxima = dict.fromkeys(layers, 0.0)

    def recorder(name):
        def measure(module, args):
            maxima[name] = max(maxima[name], float(args[0].abs().amax()))

        return measure

    handles = [layer.register_forward_pre_hook(recorder(name)) for name, layer in layers.items()]
    try:
        for task in ("fine", "repeat", "chart", "optical"):
            optical = task in ("chart", "optical")
            b = batch(
                "optical" if optical else task,
                128,
                "cpu",
                chart=task == "chart",
                general_geometry=True,
            )
            predict(model, b, optical)
        if stress:
            # Include out-of-distribution clipped activations without reusing
            # the engine benchmark draws or any of the held-out photographs.
            model.set_noise(0.00045, 4e-7)
            colors = torch.tensor([[0, 1, 1, 2]])
            g = torch.Generator().manual_seed(772122)
            for std in (0.25, 0.6, 1.0):
                raw = torch.randn(1, 4, 192, 192, generator=g) * std + 0.15
                model(raw.clamp(-0.025, 1), None, colors)
    finally:
        for handle in handles:
            handle.remove()
    if not all(0 < x < 65504 for x in maxima.values()):
        raise ValueError("Invalid synthetic activation ranges")
    return maxima


def quantize(layers, maxima):
    def activation(scale):
        def round_input(module, args):
            return (scaled_e4m3(args[0], scale),)

        return round_input

    for name, layer in layers.items():
        layer.weight.copy_(scaled_e4m3(layer.weight, layer.weight.abs().amax()))
        layer.register_forward_pre_hook(activation(layer.weight.new_tensor(maxima[name])))


@torch.inference_mode()
def screen(checkpoint):
    binding = digest(checkpoint)
    model = load_unified(checkpoint, binding, device="cpu")[0]
    layers = deep_layers(model)
    if digest(CANONICAL) != INDEX_SHA:
        raise ValueError("Changed observations")
    records = [
        r
        for r in selected_records(json.loads(CANONICAL.read_text())["records"])
        if r["stage"] == "photo"
    ]

    def scores():
        values = {}
        for r in records:
            if digest(Path(r["arrays"]["path"])) != r["arrays"]["sha256"]:
                raise ValueError("Changed observation")
            for row in _primary_batch(model, r, device="cpu"):
                values[row["id"], row["condition"], row["input_sha256"]] = row["metrics"][
                    "srgb_psnr"
                ]
        if len(values) != 112:
            raise ValueError("Incomplete panel")
        return values

    with ieee_fp32():
        maxima = calibrate(model, layers)
        original = scores()
        quantize(layers, maxima)
        low = scores()
    rows = [
        {
            "source": k[0],
            "condition": k[1],
            "input_sha256": k[2],
            "control_db": v,
            "simulated_db": low[k],
        }
        for k, v in original.items()
    ]
    deltas = {}
    for cond in sorted({r["condition"] for r in rows} | {"ordinary"}):
        matching = [
            r
            for r in rows
            if (
                r["condition"] not in ("adc-only", "highlights")
                if cond == "ordinary"
                else r["condition"] == cond
            )
        ]
        deltas[cond] = statistics.mean(r["simulated_db"] - r["control_db"] for r in matching)
    return {
        "checkpoint": binding,
        "script_sha256": digest(__file__),
        "index_sha256": INDEX_SHA,
        "scope": "CPU FP32, simulated E4M3 inputs and weights, 16 synthetic calibration examples, no timing",
        "activation_maxima": maxima,
        "delta_db": deltas,
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = screen(a.checkpoint)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["delta_db"])
