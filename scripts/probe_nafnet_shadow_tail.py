"""Measure the response to Stage 1B's calibrated negative samples on exact dark flats."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import REGISTRY, sha
from sensor_tail_training import SensorTailCalibration

from demosaic.cfa import PATTERNS, color_indices, mosaic, unpack
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode


def probe(checkpoint):
    config = json.loads(Path("configs/nafnet-continuation.json").read_text())
    fit = Path(config["tail_calibration"])
    if sha(fit) != config["tail_calibration_sha256"]:
        raise ValueError("Expected the calibration registered for Stage 1B")
    tails = SensorTailCalibration(json.loads(fit.read_text()), "cuda")
    profiles = json.loads(REGISTRY.read_text())["profiles"]
    checkpoints = {"Quality": MODES["quality"].sha256, checkpoint.stem: sha(checkpoint)}
    models = {
        "Quality": load_mode("quality", checkpoint_path("quality"), checkpoints["Quality"])[0],
        checkpoint.stem: load_mode("unified", checkpoint, checkpoints[checkpoint.stem])[0],
    }
    with torch.inference_mode(), ieee_fp32():
        rows, sites = evaluate(models, tails, profiles)
    summary = {}
    for name, metrics in sites.items():
        summary[name] = {}
        for key in ("green_darkening", "rgb_rms_before", "rgb_rms_after"):
            values = [m[key] for m in metrics]
            summary[name][key] = {
                "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.90)),
            }
    return {
        "checkpoint_sha256": checkpoints,
        "calibration_sha256": sha(fit),
        "program_sha256": sha(Path(__file__)),
        "tail_sampler_sha256": sha(Path("scripts/sensor_tail_training.py")),
        "registry_sha256": sha(REGISTRY),
        "torch": str(torch.__version__),
        "policy": "Single exposures, zero lens prior, direct untiled CUDA IEEE FP32",
        "scope": "128 synthetic 192-square constant RGB exposures. RGB = level times [0.8,1,1.2]. "
        "Matched Poisson + Gaussian draws with and without the calibrated negative tail, "
        "signed 1/65535 ADC. Compare a 5x5 window at each changed site at least 16 px "
        "inside the frame. Green darkening is the largest drop from the unaltered restoration. "
        "RGB RMS is against the exact flat. All three use camera-linear DN16.",
        "exposures": len(rows),
        "changed_sites": sum(r["changed_sites"] for r in rows),
        "interior_sites": sum(len(r["interior_yx"]) for r in rows),
        "summary": summary,
        "rows": rows,
    }


def evaluate(models, tails, profiles):
    levels = (0.002, 0.008, 0.020, 0.050)
    cases = itertools.product(range(4), levels, ("iso6400", "station-fit"), sorted(PATTERNS))
    wb = torch.tensor([[1.6, 1.0, 1.7]], device="cuda").expand(2, -1)
    matrix = torch.eye(3, device="cuda").expand(2, -1, -1)
    rows = []
    sites = {key: [] for key in models}
    for index, (repeat, level, profile, pattern) in enumerate(cases):
        seed = 36291000 + index
        gen = torch.Generator(device="cuda").manual_seed(seed)
        colors = color_indices(pattern, device="cuda")[None]
        target = torch.tensor([0.8, 1.0, 1.2], device="cuda").view(1, 3, 1, 1) * level
        mean = mosaic(target.expand(-1, -1, 192, 192), colors)
        shot, read = (profiles[profile][k] for k in ("shot", "read"))
        raw = torch.poisson(mean / shot, generator=gen) * shot
        raw += torch.randn(raw.shape, device="cuda", generator=gen) * read**0.5
        raw = raw.clamp_min(-0.025)
        batch = {
            "domain": "flat",
            "target": target.expand(-1, -1, 192, 192),
            "colors": colors,
            "shot": raw.new_tensor([shot]),
            "read": raw.new_tensor([read]),
            "raw": raw,
        }
        tails.apply(batch, gen, negative_only=True)
        pair = (torch.cat([raw, batch["raw"]]).clamp(-0.03, 1) * 65535).round() / 65535
        changed = unpack(pair[:1] - pair[1:])[0, 0]
        coords = changed.nonzero().tolist()
        interior = [(y, x) for y, x in coords if 16 <= min(y, x) and max(y, x) < 176]
        row = {
            "seed": seed,
            "repeat": repeat,
            "level": level,
            "profile": profile,
            "pattern": pattern,
            "shot": shot,
            "read": read,
            "changed_sites": len(coords),
            "interior_yx": interior,
            "packed_pair_sha256": hashlib.sha256(pair.cpu().numpy().tobytes()).hexdigest(),
            "models": {},
        }
        rows.append(row)
        if not interior:
            continue
        for name, model in models.items():
            model.set_noise(shot, read)
            image = model(pair, pair.clamp_min(0) * shot + read, colors.expand(2, -1), wb, matrix)
            if not image.isfinite().all():
                raise ValueError(f"Nonfinite {name} output at seed {seed}")
            errors = ((image - target) * 65535).cpu().numpy()
            metrics = []
            for y, x in interior:
                before, after = errors[:, :, y - 2 : y + 3, x - 2 : x + 3]
                metrics.append(
                    {
                        "green_darkening": float(max(0, (before[1] - after[1]).max())),
                        "rgb_rms_before": float(np.sqrt(np.mean(before**2))),
                        "rgb_rms_after": float(np.sqrt(np.mean(after**2))),
                    }
                )
            row["models"][name] = metrics
            sites[name].extend(metrics)
    return rows, sites


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = probe(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
