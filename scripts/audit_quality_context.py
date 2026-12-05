"""Measure the contribution of Quality's semantic offsets on fixed development observations."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from demosaic import pretrained_rgb
from demosaic.precision import ieee_fp32
from demosaic.unified_gat import signed_gat
from demosaic.vst import GeneralizedAnscombe
from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch, sha


def stable_features(original, *args, **kwargs):
    rgb, norm, noise, condition, offset, span = original(*args, **kwargs)
    profiles = kwargs["photometry_profiles"]
    if not isinstance(condition, torch.Tensor):
        raise ValueError("The intervention requires the eager dense conditioning tensor")
    zero = torch.zeros_like(offset)
    whites = []
    for i, (transform, scale, _) in enumerate(profiles):
        white = torch.ones_like(offset[i : i + 1])
        whites.append(transform(white) if transform is not None else white / scale)
    sigma = noise[:, :, :1, :1] * span
    new_span = 0.32 * torch.cat(whites) + 8 * sigma
    measured = (condition[:, :3] * span + offset * condition[:, 3:6]) / new_span
    anchors = pretrained_rgb.stabilized_photometry(profiles, zero, new_span).expand(
        -1, -1, *rgb.shape[-2:]
    )
    new_condition = torch.cat((measured, condition[:, 3:6], anchors, condition[:, 9:]), dim=1)
    return rgb, rgb / new_span, noise * span / new_span, new_condition, zero, new_span


def standard_noise(profile):
    a = profile.shot
    c = profile.read + 0.375 * a**2
    return ((a + c) ** 0.5 + c**0.5) / 2


def signed_forward(profile, raw):
    return signed_gat(raw, profile.shot, profile.read) / standard_noise(profile)


def signed_inverse(profile, value):
    return signed_gat(value * standard_noise(profile), profile.shot, profile.read, inverse=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path, help="Fixed subset's matched Quality observations")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--fixed-span",
        action="store_true",
        help="Use signed-GAT white and detector noise to set the coordinates",
    )
    p.add_argument(
        "--signed", action="store_true", help="Use the signed extension and exact algebraic inverse"
    )
    a = p.parse_args()
    control = json.loads(a.control.read_text())
    digest = mode_digest("quality")
    if (control["checkpoint"], control["inventory"], sha(CANONICAL)) != (
        digest,
        INDEX_SHA,
        INDEX_SHA,
    ):
        raise ValueError("Quality control and development observations differ")
    records = json.loads(CANONICAL.read_text())["records"]
    net = load_mode("quality", checkpoint_path("quality"), digest)[0]
    calls = []

    def zero_offsets(module, inputs, result):
        calls.append(1)
        if isinstance(result, tuple):
            return tuple(torch.zeros_like(v) for v in result)
        return torch.zeros_like(result)

    hook = net.context.register_forward_hook(zero_offsets)
    rows = []
    with ExitStack() as scope:
        scope.enter_context(ieee_fp32())
        if a.fixed_span:
            original = pretrained_rgb.physical_rgb_features
            scope.enter_context(
                patch.object(
                    pretrained_rgb,
                    "physical_rgb_features",
                    lambda *x, **kw: stable_features(original, *x, **kw),
                )
            )
        if a.signed:
            scope.enter_context(patch.object(GeneralizedAnscombe, "forward", signed_forward))
            scope.enter_context(patch.object(GeneralizedAnscombe, "inverse", signed_inverse))
        for i in control["indices"]:
            r = records[i]
            if sha(r["arrays"]["path"]) != r["arrays"]["sha256"]:
                raise ValueError("Sensor input changed")
            rows.extend(_primary_batch(net, r))
    hook.remove()
    if len(calls) < len(control["indices"]):
        raise ValueError("The intervention did not reach every input")
    scores = defaultdict(list)
    for c, r in zip(control["rows"], rows, strict=True):
        if {k: v for k, v in c.items() if k != "metrics"} != {
            k: v for k, v in r.items() if k != "metrics"
        }:
            raise ValueError("Control and intervention samples differ")
        stage = r["stage"]
        metric = "srgb_psnr" if stage == "photo" else "sensor_psnr"
        v, w = c["metrics"][metric], r["metrics"][metric]
        if v is None and w is None:
            continue
        for key in (stage, r.get("condition", r.get("scene"))):
            scores[key].append((v, w))
    means = {}
    for key, pairs in scores.items():
        x, y = np.asarray(pairs).T
        means[key] = {
            "full": float(x.mean()),
            "zero_context": float(y.mean()),
            "paired_change": float((y - x).mean()),
            "observations": len(x),
        }
    result = {
        "checkpoint": digest,
        "control_sha256": sha(a.control),
        "evaluator_sha256": sha(__file__),
        "inventory": INDEX_SHA,
        "indices": control["indices"],
        "intervention": "Zero every encoder and bottleneck feature returned by the semantic context, preserving all inputs and weights.",
        "fixed_span": a.fixed_span,
        "signed_coordinates": a.signed,
        "means": means,
        "rows": rows,
    }
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
