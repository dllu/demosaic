"""Measure distant lamp transfer and sensitivity to the tile origin on a common sensor canvas."""

import argparse
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish

from demosaic.cfa import unpack
from demosaic.inference import restore_tiled
from demosaic.naf_engine import NARROW_SIZES, load_naf_engine, narrow_directory
from demosaic.unified_inference import load_unified


@torch.inference_mode()
def audit(ck, *, narrow_overlap=False, local_size=None, deep_fp8=False):
    sha = digest(ck)
    root = ROOT / "trt" / sha
    g = torch.Generator(device="cuda").manual_seed(758223)
    shot, read = 0.0018, 8e-6
    # Four RGGB phases. A 16x16 saturated square centered at (64,64)
    # changes only the local observation. All other codes are identical.
    raw = (
        torch.randn(1, 4, 576, 576, generator=g, device="cuda") * (shot * 0.009 + read) ** 0.5
        + 0.009
    )
    raw = (raw * 16383).round() / 16383
    colors = torch.tensor([0, 1, 1, 2])
    base = raw[..., :512, :512]
    lamp = base.clone()
    lamp[..., 28:36, 28:36] = 1
    rows = {}
    policies = [
        ("bounded", root),
        ("single", root / "single-pass"),
        ("local", root / "local-pass"),
    ]
    if local_size is not None:
        policies = [("local32", root / narrow_directory(local_size, deep_fp8=deep_fp8))]
    elif narrow_overlap:
        policies.append(("local32", root / "local-pass-32"))
    for key, directory in policies:
        model, state, policy = load_unified(ck, sha, device="cuda")
        binding = load_naf_engine(directory, model, state, policy, fp8_benchmark=deep_fp8)

        def render(packed, model=model, policy=policy, key=key):
            before = model.neural_engine.tiles
            rgb, record = restore_tiled(
                model, unpack(packed)[0, 0].cpu(), colors, shot=shot, read=read, **policy
            )
            if model.neural_engine.tiles - before != record["tiles"] * (
                16 if key == "bounded" else 1
            ):
                raise RuntimeError("Unaccelerated test tile")
            return rgb

        dark = render(base)
        response = render(lamp) - dark
        shifted = render(raw[..., 64:, 64:])
        if not all(x.isfinite().all() for x in (dark, response, shifted)):
            raise ValueError("Non-finite sensor reconstruction")

        def stats(x):
            code = 65535 * x.float()
            return {"rms": code.square().mean().sqrt().item(), "max_abs": code.abs().max().item()}

        rows[key] = {
            "engine": binding,
            "tile": policy["tile"],
            "overlap": policy["overlap"],
            "lamp_lower_right": stats(response[..., 384:, 384:]),
            "lamp_far_strip": stats(response[..., :, 384:]),
            "origin_128_interior": stats(
                dark[..., 192:960, 192:960] - shifted[..., 64:832, 64:832]
            ),
            "origin_128_border": stats(dark[..., 128:192, 192:960] - shifted[..., :64, 64:832]),
        }
        del model
    return {
        "checkpoint": sha,
        "script": digest(__file__),
        "noise": [shot, read],
        "units": "linear camera RGB DN16",
        "seed": 758223,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--narrow-overlap", action="store_true")
    flags.add_argument("--local-size", type=int, choices=NARROW_SIZES)
    parser.add_argument("--deep-fp8", action="store_true")
    a = parser.parse_args()
    if a.deep_fp8 and not a.local_size:
        parser.error("--deep-fp8 requires --local-size")
    publish(
        a.output,
        audit(
            a.checkpoint,
            narrow_overlap=a.narrow_overlap,
            local_size=a.local_size,
            deep_fp8=a.deep_fp8,
        ),
    )
