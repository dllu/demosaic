"""Factor the response at observed green sites into the skip, hidden features and RGB head."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import REGISTRY, sha
from probe_nafnet_specks import (
    CIRCULAR,
    EARLY,
    cab,
    endpoint,
    load_models,
    marginalize,
    read,
    read_prior,
    set_camera,
    write,
)
from scipy.ndimage import median_filter

from demosaic.bayer_geometry import tile_offsets
from demosaic.cfa import pack
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.unified_gat import signed_gat
from demosaic.unified_inference import load_unified


def model_inputs(planes, colors, wb, matrix, noise):
    x = pack(planes[:, None])
    return (
        x,
        x.clamp_min(0) * noise["shot"] + noise["read"],
        colors.expand(len(x), -1),
        torch.as_tensor(wb).float().expand(len(x), -1),
        torch.as_tensor(matrix).float().expand(len(x), -1, -1),
    )


def green_sites(raw, colors, case):
    """Select from the RAW alone, including sites where neither model produces a speck."""
    x, y, w, h = case["sensor_xywh"]
    noise = case["noise"]
    # Keep the Bayer origin even and the patch divisible by the encoder stride.
    ox, oy = x - 32 - x % 2, y - 32 - y % 2
    tile = np.array(raw[oy : oy + 224, ox : ox + 224], copy=True)
    med = np.empty_like(tile)
    green = np.zeros_like(tile, dtype=bool)
    for phase in range(4):
        s = np.s_[phase // 2 :: 2, phase % 2 :: 2]
        med[s] = median_filter(tile[s], 5)
        green[s] = colors[phase].item() == 1
    inside = np.zeros_like(green)
    inside[y - oy : y - oy + h, x - ox : x - ox + w] = True
    sigma = np.sqrt(noise["shot"] * med.clip(0) + noise["read"])
    floor = endpoint(noise)
    select = inside & green & (tile < med - 4 * sigma) & (tile < floor) & (med > floor)
    yy, xx = np.where(select)
    planes = np.stack([np.where(select, a, tile) for a in (med, floor, tile)])
    return torch.from_numpy(planes), (oy, ox), yy, xx


def trace_case(models, raw, colors, wb, matrix, case):
    planes, origin, y, x = green_sites(raw, colors, case)
    noise = case["noise"]
    args = model_inputs(planes, colors, wb, matrix, noise)
    base = signed_gat(planes[:, None], **noise)[:, 0, y, x]
    result = {
        "origin_yx": list(origin),
        "sensor_xy": np.stack([x + origin[1], y + origin[0]], axis=1).tolist(),
        "noise": noise,
        "raw": planes[:, y, x].tolist(),
        "anchor": base.tolist(),
        "combinations": {},
    }
    for trunk, (model, _, _) in models.items():
        field = set_camera(model, case)
        flow = tile_offsets(args[0], [origin] * 3, raw.shape, field)
        hidden = []
        hook = model.backbone.ending.register_forward_pre_hook(
            lambda module, inputs, saved=hidden: saved.append(inputs[0])
        )
        try:
            z = model(*args, lens_offsets=flow, return_gat=True)[:, 1, y, x]
        finally:
            hook.remove()
        (features,) = hidden
        a, b = [torch.tensor(v).reshape(1, 1, 1, 1) for v in (noise["shot"], noise["read"])]
        black, span = model.exposure_coordinates(a, b, model.noise_scale(a, b))
        result["intro_floor"] = black.item()
        result["span"] = span.item()
        # The last layer is linear. Resolve its exact signed contribution at
        # each of the 3x3 taps, without changing either checkpoint in memory.
        patches = features.unfold(2, 3, 1).unfold(3, 3, 1)[:, :, y - 1, x - 1]
        for head, (donor, _, _) in models.items():
            conv = donor.backbone.ending
            terms = patches * conv.weight[1][None, :, None] * span.item()
            correction = terms.sum((1, 3, 4)) + conv.bias[1] * span.item()
            restored = base + correction
            if head == trunk:
                torch.testing.assert_close(restored, z, atol=2e-6, rtol=0)
            row = {
                "residual_gat": correction.tolist(),
                "green_dn16": (
                    65535 * signed_gat(restored[:, None, None, :], **noise, inverse=True)[:, 0, 0]
                ).tolist(),
            }
            if head == trunk:
                delta = terms[2] - terms[1]
                row["below_floor_sum_by_tap"] = delta.sum((0, 1)).tolist()
                row["below_floor_sum_by_channel"] = delta.sum((1, 2, 3)).tolist()
            result["combinations"][trunk + "/" + head] = row
    return result


def summarize(cases):
    groups = {}
    for profile in ("iso6400", "station-fit"):
        records = [v for k, v in cases.items() if k.split("/")[1] == profile]
        base = np.concatenate([c["anchor"] for c in records], axis=1)
        group = {"green_sites": base.shape[1], "combinations": {}}
        for name in records[0]["combinations"]:
            r = [c["combinations"][name] for c in records]
            correction = np.concatenate([v["residual_gat"] for v in r], axis=1)
            output = np.concatenate([v["green_dn16"] for v in r], axis=1)
            row = {}
            for label, i, j in (
                ("median_to_floor", 0, 1),
                ("floor_to_raw", 1, 2),
                ("median_to_raw", 0, 2),
            ):
                row[label] = {
                    "fraction_cancelled": float(
                        (correction[j] - correction[i]).sum() / (base[i] - base[j]).sum()
                    ),
                    "mean_green_drop_dn16": float((output[i] - output[j]).mean()),
                }
            if "below_floor_sum_by_tap" in r[0]:
                taps = np.sum([v["below_floor_sum_by_tap"] for v in r], axis=0)
                row["center_tap_share_of_net_compensation"] = float(taps[1, 1] / taps.sum())
            group["combinations"][name] = row
        groups[profile] = group
    return groups


def sweep(models, quality, circular):
    """Move one green sample through the transform endpoint while fixing every other code."""
    profiles = read(REGISTRY)["profiles"]
    assert circular.read_likelihood == read_prior()
    unguarded = copy.copy(circular)
    unguarded.read_likelihood = None
    rows = []
    for profile in ("iso6400", "station-fit"):
        noise = profiles[profile]
        floor = np.nextafter(np.float32(endpoint(noise)), np.float32(-np.inf)).item()
        levels = [0.008, 0.0, floor, -0.008, -0.012, -0.016, -0.020, -0.026]
        for seed in range(4):
            rng = np.random.default_rng(87103 + seed)
            truth = 0.008
            a, b = noise["shot"], noise["read"]
            raw = rng.poisson(truth / a, (128, 128)) * a + rng.normal(0, np.sqrt(b), (128, 128))
            planes = torch.from_numpy(np.broadcast_to(raw, (len(levels), 128, 128)).copy()).float()
            y, x = (64, 65) if seed % 2 else (65, 64)
            planes[:, y, x] = torch.tensor(levels)
            args = model_inputs(
                planes, torch.tensor([0, 1, 1, 2]), [1.6, 1.0, 1.7], torch.eye(3), noise
            )
            record = {
                "profile": profile,
                "seed": 87103 + seed,
                "yx": [y, x],
                "input": levels,
                "green_dn16": {},
            }
            networks = {
                "Quality": quality,
                "Quality without context": quality,
                "Circular-pupil": circular,
                "Circular-pupil without likelihood": unguarded,
                **{k: v[0] for k, v in models.items()},
            }
            for label, model in networks.items():
                model.set_noise(a, b)
                opts = {"use_context": False} if label == "Quality without context" else {}
                green = model(*args, **opts)[:, 1, y, x] * 65535
                record["green_dn16"][label] = green.tolist()
            guarded = model_inputs(
                marginalize(planes, b), args[2][0], args[3][0], args[4][0], noise
            )
            for name, (model, _, _) in models.items():
                green = model(*guarded)[:, 1, y, x] * 65535
                record["green_dn16"][name + " with likelihood"] = green.tolist()
            rows.append(record)
    return rows


def flats(model):
    """Control for damage to ordinary dark samples, with no injected impulses."""
    rows = []
    for profile in ("iso6400", "station-fit"):
        noise = read(REGISTRY)["profiles"][profile]
        a, b = noise["shot"], noise["read"]
        model.set_noise(a, b)
        for truth in (0.0, 0.001, 0.002, 0.008):
            rng = np.random.default_rng(3157)
            shape = (4, 128, 128)
            raw = rng.poisson(truth / a, shape) * a + rng.normal(0, np.sqrt(b), shape)
            planes = torch.from_numpy(raw).float()
            row = {"profile": profile, "level": truth, "metrics": {}}
            for label, batch in (
                ("original", planes),
                ("floor", planes.clamp_min(endpoint(noise))),
                ("likelihood", marginalize(planes, b)),
            ):
                args = model_inputs(
                    batch, torch.tensor([0, 1, 1, 2]), [1.6, 1.0, 1.7], torch.eye(3), noise
                )
                errors = (model(*args)[:, :, 16:-16, 16:-16] - truth) * 65535
                row["metrics"][label] = {
                    "rgb_bias_dn16": errors.mean((0, 2, 3)).tolist(),
                    "rms_dn16": errors.square().mean().sqrt().item(),
                }
            rows.append(row)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    models = load_models()
    circular_sha = read(CIRCULAR)["checkpoint_sha256"]
    circular = load_unified(
        Path(".cache/unified-v10/local-evidence/circular-pupil-576.safetensors"),
        circular_sha,
        device="cpu",
    )[0]
    quality = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)[0]
    if next(quality.parameters()).is_cuda:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the empty string for this CPU probe")
    result = {
        "program_sha256": sha(Path(__file__)),
        "helpers_sha256": sha(Path(__file__).with_name("probe_nafnet_specks.py")),
        "checkpoints": {k: v[1]["loaded_sha256"] for k, v in models.items()},
        "torch": str(torch.__version__),
        "registry_sha256": sha(REGISTRY),
        "registration_sha256": sha(EARLY / "fixed-run.json"),
        "precision": "CPU FP32",
        "read_likelihood": vars(read_prior()),
        "state_order": ["same-phase median", "root endpoint", "original"],
        "combination_order": "feature extractor / output convolution",
    }
    result["checkpoints"].update(
        {"Quality": MODES["quality"].sha256, "Circular-pupil": circular_sha}
    )
    result["sweep"] = sweep(models, quality, circular)
    print("Single-site sweeps complete", flush=True)
    result["flat_20k"] = flats(models["+20k"][0])
    raw, colors, wb, matrix, cases = cab()
    result["cases"] = {k: trace_case(models, raw, colors, wb, matrix, c) for k, c in cases.items()}
    result["summary"] = summarize(result["cases"])
    write(args.output / "weights.json", result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
