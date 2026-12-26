"""Isolate negative-tail, optical and tiling effects on fixed evaluation data only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_native_cab_specks import specks
from benchmark_sensor_backbones import ROOT, digest
from bind_native_backbone_endpoint import publish
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch
from fixed_qualitative import REGISTRY, checked, display, observation
from nafnet_continuation_data import parent_endpoint, read
from review_ca_plaque import edge_metrics

from demosaic.inference import positions, restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.precision import ieee_fp32
from demosaic.read_likelihood import ReadLikelihood
from demosaic.unified_gat import signed_gat
from demosaic.unified_inference import load_unified

SCENES = ("7D-1", "LucieB_bedroom_tapestry")
RESULTS = Path("docs/results")
MODES = ("current", "off", "impulse")


class TailControl:
    def __init__(self, likelihood, mode):
        self.likelihood, self.mode = likelihood, mode

    def marginalize(self, raw, read):
        if self.mode == "off":
            return raw
        cleaned = self.likelihood.marginalize(raw, read)
        if self.mode == "current":
            return cleaned
        if self.mode != "impulse":
            raise ValueError(self.mode)
        sigma = torch.as_tensor(read, device=raw.device).reshape(-1, 1, 1, 1).sqrt()
        return torch.where(raw < -3.5 * sigma, cleaned, raw)


def panel_records():
    records = [
        r
        for r in read(checked(CANONICAL, INDEX_SHA))["records"]
        if r["context"].get("scene") in SCENES
    ]
    for r in records:
        checked(Path(r["arrays"]["path"]), r["arrays"]["sha256"])
    return records


def input_stats(out, cfg):
    """Measure raw input changes separately from masked reconstruction PSNR."""
    run = cfg["directional"]
    _, sha, recipe, _ = parent_endpoint(ROOT / run["run_name"], run["steps"])
    model = ReadLikelihood(**recipe["read_likelihood"])
    report = {
        "canonical": INDEX_SHA,
        "program_sha256": digest(__file__),
        "directional": sha,
        "likelihood": vars(model),
        "units": "raw codes scaled by 65535",
        "scenes": {},
    }
    records = panel_records()
    for scene in SCENES:
        rows = [r for r in records if r["context"]["scene"] == scene]
        arrays, noise = [], []
        for r in rows:
            with np.load(r["arrays"]["path"]) as f:
                packed = torch.from_numpy(f["packed"])
            arrays.append(packed)
            noise.extend([r["context"]["noise"]["read"]] * len(packed))
        p = torch.cat(arrays)
        v = torch.tensor(noise).reshape(-1, 1, 1, 1)
        current = model.marginalize(p, v)
        row = report["scenes"][scene] = {
            "patches": len(p),
            "pixels": p.numel(),
            "below_zero": int((p < 0).sum()),
            "below_3_5_sigma": int((p < -3.5 * v.sqrt()).sum()),
            "hashes": [r["arrays"]["sha256"] for r in rows],
        }
        for mode in ("off", "impulse"):
            x = (current - TailControl(model, mode).marginalize(p, v)).double() * 65535
            row["current_minus_" + mode] = {
                "mean": float(x.mean()),
                "rms": float(x.square().mean().sqrt()),
                "max_abs": float(x.abs().max()),
            }
    publish(out / "read-inputs.json", report)


def camera_scores(model, records):
    result = {}
    with ieee_fp32():
        for scene in SCENES:
            pairs = []
            for r in records:
                if r["context"].get("scene") == scene:
                    pairs.extend(_primary_batch(model, r))
            if not pairs:
                raise ValueError("Missing camera panel")
            scores = [r["metrics"]["sensor_psnr"] for r in pairs]
            result[scene] = {
                "mean_db": float(np.mean(scores)),
                "sensor_psnr_db": scores,
                "ids": [r["id"] for r in pairs],
            }
    return result


def render(model, inputs, case, policy):
    raw, colors, wb, matrix = inputs
    ca = case["joint_ca"]
    model.optical_sigma = ca["blur"]["sigma_rgb_px"]
    model.saturation_cutoff = ca["saturation_cutoffs_per_phase"]
    field = RadialCA(**ca["profile"]) if ca["profile"] is not None else None
    output, _ = restore_tiled(
        model,
        raw,
        colors,
        wb=wb,
        matrix=matrix,
        roi=case["sensor_xywh"],
        **case["noise"],
        lens_profile=field,
        **policy,
    )
    if not output.isfinite().all():
        raise ValueError("Non-finite output on fixed grid")
    return output.cpu()


def seam_mask(shape, roi, tile, overlap):
    # Count the entire overlap band, including a potentially longer last overlap.
    x, y, w, h = roi

    def axis(size, start, length):
        padded = max(tile, (size + overlap - 1) // overlap * overlap)
        coord = torch.arange(start, start + length)
        starts = positions(padded, tile, tile - overlap)
        return sum(((coord >= p) & (coord < p + tile)).int() for p in starts) > 1

    return axis(shape[0], y, h)[:, None] | axis(shape[1], x, w)[None, :]


def shifts(reference, image, mask):
    delta = (reference - image) * 65535

    def stats(x):
        if not x.numel():
            return None
        return {
            "samples": x.numel(),
            "rms": x.square().mean().sqrt().item(),
            "maximum": x.abs().max().item(),
        }

    return {
        "all": stats(delta),
        "overlap": stats(delta[:, mask]),
        "interior": stats(delta[:, ~mask]),
    }


def audit_tiles(model, inputs, case, policy):
    original = model.sensor_residual
    prior = getattr(model, "native_tile_alignment", 2)
    outputs, masks = {}, {}
    try:
        model.sensor_residual = model.patch_residual
        for tile, overlap in ((384, 64), (384, 32), (512, 64)):
            key = f"{tile}/{overlap}"
            model.native_tile_alignment = overlap
            options = dict(policy, tile=tile, overlap=overlap, batch_size=1, feather_overlap=True)
            outputs[key] = render(model, inputs, case, options)
            masks[key] = seam_mask(inputs[0].shape, case["sensor_xywh"], tile, overlap)
    finally:
        model.sensor_residual = original
        model.native_tile_alignment = prior
    return {
        key: shifts(outputs["384/64"], outputs[key], masks[key] | masks["384/64"])
        for key in ("384/32", "512/64")
    }


def plaque(model, inputs, policy, cfg, path):
    binding = read(path)
    original = model.forward
    case = {
        "sensor_xywh": binding["sensor_xywh"],
        "noise": binding["noise"],
        "joint_ca": {
            "profile": binding["supplied_radial_field"],
            "blur": {"sigma_rgb_px": binding["supplied_sigma_rgb_px"]},
            "saturation_cutoffs_per_phase": binding["detector_cutoffs"],
        },
    }
    spec = cfg["scenes"]["plaque"]["regions"]["celebration"]["star_profile"]
    rows = (spec["row_in_crop"], *spec["verification_rows"])
    result = {"receipt": digest(path), "stages": {}}
    try:
        for stage in ("base", "optical", "proposal", "final"):

            def output(*args, key=stage, **kwargs):
                z, parts = original(*args, **kwargs, return_gat=True, return_stages=True)
                return signed_gat(
                    z if key == "final" else parts[key], model.shot, model.read, inverse=True
                )

            model.forward = output
            rgb = render(model, inputs, case, policy).numpy()
            if stage == "final":
                ref = checked(
                    path.with_name("calibrated-plaque-linear.npy"), binding["linear_sha256"]
                )
                if np.max(np.abs(rgb - np.load(ref))) > 3e-6:
                    raise ValueError("Calibrated star replay differs")
            result["stages"][stage] = {
                row: [
                    edge_metrics(rgb, row, center, d, side)
                    for center, distances in zip(
                        spec["centers_in_crop"], spec["dark_window_distances"], strict=True
                    )
                    for side, d in zip((-1, 1), distances, strict=True)
                ]
                for row in rows
            }
    finally:
        model.forward = original
    return result


@torch.inference_mode()
def audit(out, cfg):
    torch.set_num_threads(3)
    registry = read(REGISTRY)
    fixed = RESULTS / "native-nafnet-envelope-012000/fixed-run.json"
    receipt = read(fixed)
    checked(REGISTRY, receipt["registry_sha256"])
    records = panel_records()
    jobs = {
        "quality2": (cfg["parent"], cfg["parent_step"]),
        "directional": (cfg["directional"]["run_name"], cfg["directional"]["steps"]),
        "envelope": (cfg["envelope"]["run_name"], cfg["selective"]["steps"]),
    }
    models = {}
    data = {
        "program_sha256": digest(__file__),
        "canonical": INDEX_SHA,
        "fixed_run": digest(fixed),
        "input_sha256": [r["arrays"]["sha256"] for r in records],
        "panel": "IEEE FP32 frozen sensor patches; no lens metadata",
        "fixed": "common embedded field, cutoffs and display from Envelope; candidate dark components only",
        "tiling": "eager FP16 one pass, DN16 differences against 384/64, union of overlap bands",
        "models": {},
    }
    for key, (run, step) in jobs.items():
        ck, sha, _, _ = parent_endpoint(ROOT / run, step)
        model, binding, policy = load_unified(ck, sha, device="cuda", quality2=key == "quality2")
        if policy != receipt["policy"] or (
            key == "envelope" and receipt["checkpoint_sha256"] != sha
        ):
            raise ValueError("Fixed run mismatch")
        models[key] = (model, model.likelihood, policy)
        data["models"][key] = {"binding": binding, "cameras": {}, "crops": {}}
        for mode in MODES:
            model.likelihood = TailControl(models[key][1], mode)
            data["models"][key]["cameras"][mode] = camera_scores(model, records)
        model.likelihood = models[key][1]
    publish(out / "read-panels.json", data)
    for scene in ("cab", "platform", "ifc", "plaque"):
        config = registry["scenes"][scene]
        src = registry["sources"][config["input"]]
        inputs = observation(config, checked(Path(src["path"]), src["sha256"]))
        if scene == "plaque":
            for key in ("directional", "envelope"):
                model, _, policy = models[key]
                path = RESULTS / f"native-{jobs[key][0]}-{jobs[key][1]:06d}/calibrated-plaque.json"
                data["models"][key]["plaque"] = plaque(model, inputs, policy, registry, path)
            continue
        for name, case in receipt["cases"].items():
            if not name.startswith(scene + "/"):
                continue
            for key, (model, likelihood, policy) in models.items():
                row = {
                    "roi": case["sensor_xywh"],
                    "display_ev": case["display_ev"],
                    "noise": case["noise"],
                    "dark": {},
                }
                for mode in MODES:
                    model.likelihood = TailControl(likelihood, mode)
                    image = render(model, inputs, case, policy)
                    row["dark"][mode] = specks(display(image, *inputs[2:], case["display_ev"]))
                model.likelihood = likelihood
                if key == "envelope":
                    row["tiling"] = audit_tiles(model, inputs, case, policy)
                data["models"][key]["crops"][name] = row
        del inputs
    publish(out / "diagnostics.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--inputs-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    check = input_stats if args.inputs_only else audit
    check(args.output, json.loads(Path("configs/nafnet-detail.json").read_text()))
