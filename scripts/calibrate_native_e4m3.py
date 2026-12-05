"""Measure E4M3 input ranges of hidden pointwise convolutions on admitted training measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from demosaic.unfolded import scaled_e4m3
from demosaic.unified_inference import load_unified
from demosaic.unified_naf import SensorNAF
from fixed_qualitative import sha
from naf_sensor_training import TrainingBank, draw
from unified_frame_training import calibrate_adc


def hidden_pointwise(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
        and ".blocks." in name
        and module.kernel_size == (1, 1)
        and module.groups == 1
    }


class HiddenE4M3(nn.Module):
    def __init__(self, conv, activation_range):
        super().__init__()
        self.conv = conv
        self.register_buffer("activation_range", torch.tensor(activation_range))
        self.register_buffer("weight_range", conv.weight.detach().float().abs().max())

    def forward(self, value):
        conv = self.conv
        return conv._conv_forward(
            scaled_e4m3(value, self.activation_range.float()),
            scaled_e4m3(conv.weight, self.weight_range.float()),
            conv.bias,
        )


def apply_ranges(model, path, checkpoint):
    record = json.loads(path.read_text())
    layers = hidden_pointwise(model)
    if record["checkpoint"] != checkpoint or record["ranges"].keys() != layers.keys():
        raise ValueError("Calibration does not match this model and its pointwise convolutions")
    for name, conv in layers.items():
        parent, key = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), key, HiddenE4M3(conv, record["ranges"][name]))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--photos", type=Path, default=Path(".cache/unified-gat-v1/bank2"))
    p.add_argument("--data", type=Path, default=Path(".cache/unified-v10/data"))
    a = p.parse_args()
    fingerprint = sha(a.checkpoint)
    model = load_unified(a.checkpoint, fingerprint)[0]
    if not isinstance(model, SensorNAF):
        raise TypeError("Expected a native NAF restorer")
    banks = {k: TrainingBank(a.data / k) for k in ("paired", "native")}
    banks["photo"] = TrainingBank(a.photos, "bank.json")
    layers = hidden_pointwise(model)
    ranges = {n: torch.zeros((), device="cuda") for n in layers}
    handles = []
    for n, layer in layers.items():

        def record(module, args, name=n):
            ranges[name] = torch.maximum(ranges[name], args[0].detach().abs().max().float())

        handles.append(layer.register_forward_pre_hook(record))
    try:
        for i in range(60):
            seed = 815223 + i
            gen = torch.Generator(device="cuda").manual_seed(seed)
            b = draw(banks, i + 24000, 4, 256, gen, np.random.default_rng(seed))
            calibrate_adc(b, gen, states=4 if b["domain"] == "factorial" else 1)
            model.set_noise(b["shot"], b["read"])
            with torch.autocast("cuda", torch.float16):
                model(
                    b["raw"],
                    None,
                    b["colors"],
                    b["wb"],
                    b["matrix"],
                    lens_offsets=b["field"],
                    prior_present=b["available"],
                    blur_sigma=b["blur_prior"],
                    sensor_frame=b.get("sensor_frame"),
                    saturation_cutoff=b["saturation_cutoff"],
                )
    finally:
        for hook in handles:
            hook.remove()
    result = {
        "checkpoint": fingerprint,
        "ranges": {n: float(v) for n, v in ranges.items()},
        "training_banks": {k: v.index_sha for k, v in banks.items()},
        "examples": 240,
        "first_seed": 815223,
        "source_sha256": sha(Path(__file__)),
    }
    if not all(0 < x < 65504 for x in result["ranges"].values()):
        raise ValueError("Unusable activation range")
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
