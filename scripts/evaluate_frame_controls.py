"""Blind sensor-frame calibration and a distant clipped-light intervention on disjoint photos."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.precision import ieee_fp32
from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode
from fixed_qualitative import sha
from unified_training_optics import training_lens

SEED = 9867401
ROOT = Path("docs/results")
SIZES = {"geometry": (32, 8, 96), "lamps": (96, 1, 224)}


def prepare(plan_path):
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    assert sha(manifest) == cfg["manifest_sha256"]
    rows = {
        r["id"]: r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val"
    }
    excluded = set()
    bindings = {}
    for filename in (
        "full-corpus-long100k-primary-v1/primary.json",
        "direct-ca-v1/optical.json",
        "spectral-ca-boundary-v1/confirm-snr-plan.json",
        "spectral-ca-measured-v1/headroom.json",
        "unified-physics-wide-v4/lens-estimates.json",
        "unified-physics-wide-v4/zero-ca.json",
    ):
        p = ROOT / filename
        j = json.loads(p.read_text())
        bindings[filename] = sha(p)
        excluded.update(j.get("source_averages", {}))
        for key in ("rows", "fresh_rows"):
            excluded.update(r.get("id", r.get("source_id")) for r in j.get(key, []))
    rng = np.random.default_rng(SEED)
    panels = {}
    for name, (groups, n, side) in SIZES.items():
        eligible = sorted(
            k for k, r in rows.items() if k not in excluded and min(r["shape"][:2]) >= side
        )
        selected = rng.choice(eligible, groups * n, replace=False).tolist()
        excluded.update(selected)
        panels[name] = []
        for g in range(groups):
            crops = []
            for ident in selected[g * n : (g + 1) * n]:
                src = rows[ident]
                h, w = src["shape"][:2]
                x, y = int(rng.integers(w - side + 1)), int(rng.integers(h - side + 1))
                crops.append(
                    dict(
                        id=ident,
                        source_sha256=src["cache_sha256"],
                        path=src["cache"],
                        xywh=[x, y, side, side],
                    )
                )
            panels[name].append(dict(seed=SEED + (9000 if name == "lamps" else 0) + g, crops=crops))
    plan = dict(
        seed=SEED,
        manifest_sha256=sha(manifest),
        manifest=str(manifest),
        exclusions=bindings,
        panels=panels,
        geometry="32 independent lens draws, eight different photos per lens at known sensor coordinates, every fourth lens has zero shift. No calibration coefficients are supplied. Optical blur is known zero.",
        lamps="96 independent dark photographs, two exposures per scene with a finite added light. The unchanged region shares photon and read noise exactly. Channel-dependent ADC clipping is applied before input. Distances are in native sensor pixels.",
        program_sha256=sha(Path(__file__)),
    )
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")


def contents(plan, group):
    data = []
    for row in group["crops"]:
        p = Path(plan["manifest"]).parent / row["path"]
        assert sha(p) == row["source_sha256"]
        x, y, w, h = row["xywh"]
        data.append(np.load(p, mmap_mode="r")[y : y + h, x : x + w].copy())
    return torch.as_tensor(np.stack(data), device="cuda").permute(0, 3, 1, 2).float() / 65535


def geometry(model, frame_model, scene, group, index):
    n, _, h, w = scene.shape
    g = torch.Generator(device="cuda").manual_seed(group["seed"])
    warp, _, _, truth = training_lens(n, h, g, device="cuda", return_truth=True, share_optics=True)
    frame = warp.sensor_frame
    wb = scene.new_tensor([[1.73, 1, 1.42]]).expand(n, -1)
    target = scene / wb[:, :, None, None]
    projected = warp(target)
    if index % 4 == 0:
        projected = target
        truth.zero_()
    colors = color_indices(tuple(PATTERNS)[index % 4], device="cuda")[None].expand(n, -1)
    sites = mosaic(projected, colors).clamp_min(0)
    shot, read = ((2e-5, 3e-9), (0.00018, 5e-8), (0.0012, 3e-6))[index % 3]
    raw = (
        torch.poisson(sites / shot, generator=g) * shot
        + torch.randn(sites.shape, device="cuda", generator=g) * read**0.5
    ).clamp(-0.025, 1)
    raw = (raw * 65535).round() / 65535
    model.set_noise(shot, read)
    metrics = {}
    policies = (
        [
            ("single crop", dict(sensor_frame=frame)),
            ("shared lens", dict(sensor_frame=frame, shared_frame=True)),
        ]
        if frame_model
        else [("single crop", {})]
    )
    for policy, kwargs in policies:
        rgb, aux = model(
            raw,
            None,
            colors,
            wb,
            torch.eye(3, device="cuda").expand(n, -1, -1),
            blur_sigma=(0.0, 0.0, 0.0),
            return_aux=True,
            **kwargs,
        )
        flow_error = (aux["field"] - truth).reshape(n, 2, 2, h, w).norm(dim=2)[..., 8:-8, 8:-8]
        mse = (rgb - target)[..., 8:-8, 8:-8].square().mean((1, 2, 3))
        metrics[policy] = dict(
            epe_rb=flow_error.mean((0, 2, 3)).tolist(),
            psnr=float((-10 * mse.clamp_min(1e-16).log10()).mean()),
        )
    return dict(
        index=index,
        zero_optics=bool(torch.count_nonzero(truth) == 0),
        truth_epe=truth.reshape(n, 2, 2, h, w).norm(dim=2).mean((0, 2, 3)).tolist(),
        observation_sha256=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),
        metrics=metrics,
    )


@contextlib.contextmanager
def ablation(model, mode):
    if mode == "no attention":
        body = model.backbone.m_body
        with torch.no_grad():
            saved = body._modules["nonlocal"]
            body._modules["nonlocal"] = torch.nn.Identity()
        try:
            yield
        finally:
            body._modules["nonlocal"] = saved
    elif mode == "no saturation bits" or mode == "neutral WB and matrix":
        layer = model.stem if mode == "no saturation bits" else model.metadata
        sl = slice(9, 12) if mode == "no saturation bits" else slice(0, 12)
        saved = layer.weight[:, sl].clone()
        layer.weight[:, sl].zero_()
        try:
            yield
        finally:
            layer.weight[:, sl].copy_(saved)
    else:
        yield


def lamps(model, kind, scene, group, index):
    g = torch.Generator(device="cuda").manual_seed(group["seed"])
    rng = np.random.default_rng(group["seed"])
    _, _, h, w = scene.shape
    wb = scene.new_tensor([[rng.uniform(1.25, 2.3), 1, rng.uniform(1.25, 2.3)]]).expand(2, -1)
    y, x = torch.meshgrid(
        torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij"
    )
    cx, cy = int(rng.integers(w // 2, 3 * w // 4)), int(rng.integers(h // 3, 2 * h // 3))
    radius = float(rng.uniform(5, 18))
    distance = ((x - cx).square() + (y - cy).square()).sqrt() - radius
    opacity = (0.5 - distance).clamp(0, 1)[None, None]
    rgb = scene * float(2 ** rng.uniform(-5.5, -1.0)) / wb[:1, :, None, None]
    lamp = scene.new_tensor(rng.uniform(0.55, 2.8, (1, 3, 1, 1)))
    targets = torch.cat((rgb, rgb + lamp * opacity))
    c = color_indices(tuple(PATTERNS)[index % 4], device="cuda")[None].expand(2, -1)
    ideal = mosaic(targets, c)
    shot, read = ((2e-5, 3e-9), (0.00018, 5e-8), (0.0012, 3e-6))[index % 3]
    base = (
        torch.poisson(ideal[:1] / shot, generator=g) * shot
        + torch.randn(ideal[:1].shape, device="cuda", generator=g) * read**0.5
    )
    raw = torch.cat(
        (
            base,
            base + torch.poisson((ideal[1:] - ideal[:1]).clamp_min(0) / shot, generator=g) * shot,
        )
    )
    levels = (2 ** (12 + 2 * (index % 3))) - 1
    cap = torch.tensor(rng.uniform(0.83, 1, (1, 4, 1, 1)), device="cuda", dtype=torch.float32)
    if index % 2 == 0:
        cap.fill_(1)
    limit = (cap * levels).round()
    cutoff = (limit - 0.5) / levels
    raw = torch.minimum((raw.clamp_min(-0.025) * levels).round(), limit) / levels
    kwargs = (
        {}
        if kind == "Quality"
        else dict(lens_offsets=raw.new_zeros(2, 4, h, w), blur_sigma=(0.0, 0.0, 0.0))
    )
    if kind == "frame":
        kwargs["saturation_cutoff"] = cutoff
    model.set_noise(shot, read)
    regions = {
        "near": (distance > 3) & (distance <= 12),
        "mid": (distance > 12) & (distance <= 40),
        "far": distance > 64,
    }
    for mask in regions.values():
        mask[:8] = False
        mask[-8:] = False
        mask[:, :8] = False
        mask[:, -8:] = False
    results = {}
    for mode in (
        ["full", "no attention", "no saturation bits", "neutral WB and matrix"]
        if kind == "frame"
        else ["full"]
    ):
        with ablation(model, mode):
            out = model(
                raw,
                shot * raw.clamp_min(0) + read,
                c,
                wb,
                torch.eye(3, device="cuda").expand(2, -1, -1),
                **kwargs,
            )
        row = {}
        for region, m in regions.items():
            delta = (out[1] - out[0])[:, m]
            error = (out - targets)[:, :, m]
            row[region] = dict(
                change_rms_dn16=float(delta.square().mean().sqrt() * 65535),
                shadow_psnr_change_db=float(
                    10
                    * (
                        error[0].square().mean().clamp_min(1e-18)
                        / error[1].square().mean().clamp_min(1e-18)
                    ).log10()
                ),
            )
        hot = opacity[0, 0] > 0.5
        row["lamp_mae"] = float(((out[1] - targets[1]).abs()[:, hot]).mean())
        results[mode] = row
    return dict(
        index=index,
        observation_sha256=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),
        metrics=results,
    )


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    if plan["program_sha256"] != sha(Path(__file__)):
        raise ValueError("The preregistered evaluator changed")
    quality = args.checkpoint == "quality"
    w = checkpoint_path("quality") if quality else Path(args.checkpoint)
    model, binding, _ = load_mode(
        "quality" if quality else "unified", w, mode_digest("quality") if quality else sha(w)
    )
    frame = getattr(model, "sensor_frame_geometry", False)
    rows = {}
    for name, groups in plan["panels"].items():
        if quality and name == "geometry":
            continue
        rows[name] = []
        for i, group in enumerate(groups):
            scene = contents(plan, group)
            with torch.autocast("cuda", dtype=torch.float16), ieee_fp32():
                row = (
                    geometry(model, frame, scene, group, i)
                    if name == "geometry"
                    else lamps(
                        model,
                        "frame" if frame else "Quality" if quality else "unified",
                        scene,
                        group,
                        i,
                    )
                )
            rows[name].append(row)
    result = dict(
        checkpoint=binding["loaded_sha256"],
        plan_sha256=sha(args.plan),
        rows=rows,
        precision="CUDA FP16 convolution autocast, FP32 signed GAT, projection, inverse and reported errors",
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("plan", type=Path)
    p = sub.add_parser("evaluate")
    p.add_argument("plan", type=Path)
    p.add_argument("checkpoint")
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.plan)
    else:
        run(args)
