"""Measure the estimated Adam step and EMA lag by stage in saved scratch-training states."""

import argparse
import json
import math
from pathlib import Path

import torch

from fixed_qualitative import sha
from demosaic.unified_packed_naf import PackedSensorNAF


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("states", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    with torch.device("meta"):
        model = PackedSensorNAF()
    records = []
    for path in args.states:
        st = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        g = st["opt"]["param_groups"][0]
        beta1, beta2 = g["betas"]
        groups = {}
        for idx, (name, template) in zip(g["params"], model.named_parameters()):
            w = st["model"][name].float()
            assert tuple(w.shape) == tuple(template.shape)
            if idx not in st["opt"]["state"]:
                continue
            opt = st["opt"]["state"][idx]
            step = opt["step"].item()
            v = (opt["exp_avg_sq"].float() / (1 - beta2**step)).sqrt()
            adam = (opt["exp_avg"].float() / (1 - beta1**step)) / (v + g["eps"])
            delta = g["lr"] * (adam + g["weight_decay"] * w)
            key = (
                ".".join(name.split(".")[:2])
                if name.startswith(("enc.", "dec."))
                else name.split(".")[0]
            )
            group = groups.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0])
            group[0] += w.square().sum().item()
            group[1] += delta.square().sum().item()
            group[2] += (w - st["ema"][name].float()).square().sum().item()
            group[3] += (v < g["eps"]).sum().item()
            group[4] += w.numel()
        metrics = {
            k: dict(
                relative_adam_step=math.sqrt(d / max(w, 1e-25)),
                relative_ema_lag=math.sqrt(e / max(w, 1e-25)),
                rms_step=math.sqrt(d / n),
                fraction_below_epsilon=f / n,
                parameters=n,
            )
            for k, (w, d, e, f, n) in groups.items()
        }
        records.append(dict(state_sha256=sha(path), step=st["step"], lr=g["lr"], groups=metrics))
    args.output.write_text(
        json.dumps(dict(records=records, source=sha(Path(__file__))), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
