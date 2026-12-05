"""Separate reconstruction error and repeat-exposure noise against held-out native QI targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from research_restore import load_candidate

from demosaic.ca_direct import load_direct
from demosaic.cfa import PATTERNS, color_indices, mosaic, unpack
from demosaic.color import render
from demosaic.data import camera_pair
from demosaic.precision import ieee_fp32
from demosaic.release_models import DIRECT_CA_SHA256, MODES, checkpoint_path
from demosaic.restore import load_mode


def powers(images, truth):
    if images.shape[0] < 2:
        raise ValueError("Independent repeats are required")
    images, truth = images.double(), truth.double()
    signal = truth.square().mean().item()
    error = (images - truth).square().mean().item()
    variance = images.var(0, correction=1).mean().item()
    return {
        "signal": signal,
        "error": error,
        "repeat_variance": variance,
        "bias_squared_estimate": error - variance,
        "total_snr_db": float(10 * np.log10(max(signal, 1e-20) / max(error, 1e-20))),
        "repeat_snr_db": float(10 * np.log10(max(signal, 1e-20) / max(variance, 1e-20))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument(
        "--decoder-views",
        type=int,
        choices=(1, 2),
        help="Override the checkpoint's photographic decoder view count for a controlled ablation",
    )
    p.add_argument(
        "--reuse-controls",
        type=Path,
        help="Verified Quality and Direct CA scores for identical repeated observations",
    )
    args = p.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    if sha(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Changed corpus manifest")
    candidates = {
        r["id"]: r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val" and min(r["shape"][:2]) >= 128
    }
    used = set()
    for file in ("direct-ca-v1/optical.json", "spectral-ca-measured-v1/headroom.json"):
        ref = json.loads((Path("docs/results") / file).read_text())
        for row in [*ref["rows"], *ref.get("fresh_rows", [])]:
            used.add(row.get("source_id", row.get("id")))
    seed = 763411
    rng = np.random.default_rng(seed)
    ids = rng.choice(sorted(candidates.keys() - used), args.count, replace=False)
    models = {f.stem: load_candidate(f)[0] for f in args.weights}
    if args.decoder_views is not None:
        for model in models.values():
            if not hasattr(model, "paired_views"):
                raise ValueError(
                    "Only models with a paired photographic decoder support --decoder-views"
                )
            model.paired_views = args.decoder_views == 2
    cached = {}
    direct = None
    if args.reuse_controls:
        earlier = json.loads(args.reuse_controls.read_text())
        if (
            earlier["manifest_sha256"] != sha(manifest)
            or earlier["repeats"] != args.repeats
            or earlier["checkpoints"]["Quality"] != MODES["quality"].sha256
            or earlier["checkpoints"]["Direct CA"] != DIRECT_CA_SHA256
        ):
            raise ValueError("Incompatible repeated-exposure control receipt")
        cached = {(row["id"], row["noise"]): row for row in earlier["rows"]}
    else:
        quality, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
        models = {"Quality": quality, **models}
        direct, digest = load_direct(checkpoint_path("direct-ca"), "cuda")
        if digest != DIRECT_CA_SHA256:
            raise ValueError("Direct CA control weights changed")
    profiles = {"low": (1e-5, 2e-9), "middle": (0.00016, 8e-8), "high": (0.0012, 3.2e-6)}
    rows = []
    n = args.repeats
    with torch.inference_mode(), ieee_fp32():
        for i, ident in enumerate(ids):
            src = candidates[ident]
            f = manifest.parent / src["cache"]
            if sha(f) != src["cache_sha256"]:
                raise ValueError("Changed photograph")
            arr = np.load(f, mmap_mode="r")
            y, x = [int(rng.integers(0, side - 128 + 1)) for side in arr.shape[:2]]
            rgb = (
                torch.tensor(
                    np.array(arr[y : y + 128, x : x + 128], dtype="f"), device="cuda"
                ).permute(2, 0, 1)[None]
                / 65535
            )
            inv = rgb.new_tensor(rng.uniform(0, 0.14, (1, 3, 3)))
            inv += torch.diag_embed(1 - inv.sum(2))
            matrix = inv.inverse()
            wb = rgb.new_tensor([[rng.uniform(1.25, 2.5), 1, rng.uniform(1.15, 2.45)]])
            factor = 2 ** rng.uniform(-2.5, 1.5)
            clean, gt = camera_pair(rgb * factor, inv, wb, reconstruct_highlights=True)
            colors = color_indices(tuple(PATTERNS)[i % 4], device="cuda")[None]
            sites = mosaic(clean, colors).clamp_min(0).expand(n, -1, -1, -1)
            c, w, m = colors.expand(n, -1), wb.expand(n, -1), matrix.expand(n, -1, -1)
            for k, (name, (shot, read)) in enumerate(profiles.items()):
                g = torch.Generator(device="cuda").manual_seed(seed + 3 * i + k)
                packed = (
                    torch.poisson(sites / shot, generator=g) * shot
                    + torch.randn(sites.shape, device="cuda", generator=g) * read**0.5
                )
                packed = (
                    (packed.clamp(-0.02, 1) + 0.02) / 1.02 * 65535
                ).round() / 65535 * 1.02 - 0.02
                var = packed.clamp_min(0) * shot + read
                out = {}
                for key, model in models.items():
                    model.set_noise(shot, read)
                    out[key] = model(packed, var, c, w, m)
                if direct is not None:
                    raw = unpack(packed)[:, 0]
                    out["Direct CA"] = direct(
                        raw,
                        raw.new_zeros(n, 4, 128, 128),
                        c,
                        w,
                        raw.new_full((n,), shot),
                        raw.new_full((n,), read),
                    )
                cut = (..., slice(12, -12), slice(12, -12))
                metrics = {
                    z: {
                        "camera_rgb": powers(v[cut], gt[cut]),
                        "srgb": powers(render(v, w, m)[cut], render(gt, wb, matrix)[cut]),
                    }
                    for z, v in out.items()
                }
                row = {
                    "id": ident,
                    "source_sha256": src["cache_sha256"],
                    "crop_xywh": [x, y, 128, 128],
                    "exposure": factor,
                    "noise": name,
                    "observation_sha256": hashlib.sha256(
                        packed.cpu().numpy().tobytes()
                    ).hexdigest(),
                }
                if args.reuse_controls:
                    previous = cached[(ident, name)]
                    if any(previous[key] != value for key, value in row.items()):
                        raise ValueError(
                            "Reconstructed repeated exposure differs from saved controls"
                        )
                    example = next(iter(metrics.values()))
                    for space in ("camera_rgb", "srgb"):
                        if not np.isclose(
                            example[space]["signal"],
                            previous["metrics"]["Quality"][space]["signal"],
                            rtol=1e-12,
                            atol=1e-15,
                        ):
                            raise ValueError("Target signal differs from saved control")
                    metrics.update(
                        {key: previous["metrics"][key] for key in ("Quality", "Direct CA")}
                    )
                rows.append({**row, "metrics": metrics})
    summary = {}
    for name in profiles:
        subset = [r for r in rows if r["noise"] == name]
        summary[name] = {}
        for key in subset[0]["metrics"]:
            summary[name][key] = {}
            for space in ("camera_rgb", "srgb"):
                values = [r["metrics"][key][space] for r in subset]
                d = np.array(
                    [
                        v["total_snr_db"] - r["metrics"]["Quality"][space]["total_snr_db"]
                        for r, v in zip(subset, values)
                    ]
                )
                boot = np.random.default_rng(814726).choice(d, (10000, len(d))).mean(1)
                summary[name][key][space] = {
                    **{v: np.mean([item[v] for item in values]) for v in values[0]},
                    "wins_vs_quality": int((d > 0).sum()),
                    "paired_total_snr_difference_db": float(d.mean()),
                    "paired_95pct": np.percentile(boot, [2.5, 97.5]).tolist(),
                }
    result = {
        "seed": seed,
        "sources": len(ids),
        "repeats": n,
        **(
            {"decoder_views_override": args.decoder_views} if args.decoder_views is not None else {}
        ),
        "profiles": profiles,
        "manifest_sha256": sha(manifest),
        "code_sha256": sha(Path(__file__)),
        "checkpoints": {
            "Quality": MODES["quality"].sha256,
            "Direct CA": DIRECT_CA_SHA256,
            **{w.stem: sha(w) for w in args.weights},
        },
        **({"controls_receipt_sha256": sha(args.reuse_controls)} if args.reuse_controls else {}),
        "policy": "Zero CA, native linear QI camera targets. Independent Poisson/read noise in each exposure. Negative black-corrected samples allowed. Identical observations for all models. Paired bootstrap resamples photographs.",
        "summary": summary,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        {
            k: {n: round(v["camera_rgb"]["total_snr_db"], 3) for n, v in z.items()}
            for k, z in summary.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
