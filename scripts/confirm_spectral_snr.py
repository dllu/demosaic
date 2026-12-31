"""Confirm linear SNR on a new, source-disjoint panel with frozen crops and independent reads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_spectral_repeat_snr import powers
from fixed_qualitative import sha
from research_restore import load_candidate
from safetensors import safe_open

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.data import camera_pair
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode

SEED = 1364097
PROFILES = {"low": (1e-5, 2e-9), "middle": (1.6e-4, 8e-8), "high": (1.2e-3, 3.2e-6)}
COUNT = 512
REPEATS = 6


def prepare(output, archive):
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    if sha(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Source manifest changed")
    inventory = {
        r["id"]: r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val" and min(r["shape"][:2]) >= 128
    }
    excluded = set()
    references = {}
    root = Path("docs/results")
    for filename in (
        "direct-ca-v1/optical.json",
        "spectral-ca-measured-v1/headroom.json",
        "spectral-ca-chromatic-v5/repeat-snr.json",
        "full-corpus-long100k-primary-v1/primary.json",
    ):
        path = root / filename
        reference = json.loads(path.read_text())
        excluded.update(reference.get("source_averages", {}))
        excluded.update(
            r.get("source_id", r.get("id"))
            for r in [*reference.get("rows", []), *reference.get("fresh_rows", [])]
        )
        references[filename] = sha(path)
    rng = np.random.default_rng(SEED)
    rows, crops = [], []
    for i, ident in enumerate(
        rng.choice(sorted(inventory.keys() - excluded), COUNT, replace=False)
    ):
        src = inventory[ident]
        path = manifest.parent / src["cache"]
        if sha(path) != src["cache_sha256"]:
            raise ValueError("Source hash differs")
        image = np.load(path, mmap_mode="r")
        y, x = [int(rng.integers(0, n - 127)) for n in image.shape[:2]]
        crop = np.ascontiguousarray(image[y : y + 128, x : x + 128])
        inv = rng.uniform(0, 0.14, (3, 3)).astype(np.float32)
        inv += np.diag(1 - inv.sum(1))
        rows.append(
            {
                "id": ident,
                "source_sha256": src["cache_sha256"],
                "crop_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
                "xywh": [x, y, 128, 128],
                "camera_inverse": inv.tolist(),
                "wb": [rng.uniform(1.25, 2.5), 1, rng.uniform(1.15, 2.45)],
                "exposure": 2 ** rng.uniform(-2.5, 1.5),
                "pattern": tuple(PATTERNS)[i % 4],
            }
        )
        crops.append(crop)
    np.savez_compressed(archive, crops=np.stack(crops))
    output.write_text(
        json.dumps(
            {
                "seed": SEED,
                "sources": COUNT,
                "repeats": REPEATS,
                "profiles": PROFILES,
                "eligibility": "Held-out QI validation split, excluding the canonical 427 photographic IDs, both named optical panels, the headroom control and the previous repeat study.",
                "uncertainty": "Resample whole source IDs with the same resample across all three noise levels. Report marginal 95% and Bonferroni simultaneous 95% intervals for the three paired differences.",
                "metric": "Mean per-source camera-linear SNR in dB. Total uses the known integrated RGB target. Random-only uses unbiased variance across six independently simulated exposures.",
                "source_sha256": sha(Path(__file__)),
                "manifest_sha256": sha(manifest),
                "excluded_receipts": references,
                "crop_archive_sha256": sha(archive),
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


def quality_rows(reference, plan_path):
    recorded = json.loads(reference.read_text())
    expected = {
        "plan_sha256": sha(plan_path),
        "quality_sha256": MODES["quality"].sha256,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "sources": COUNT,
        "observations": COUNT * REPEATS * len(PROFILES),
    }
    if any(recorded.get(key) != value for key, value in expected.items()):
        raise ValueError("Quality reference uses a different model, panel or compute environment")
    rows = {(r["id"], r["noise"]): r for r in recorded["rows"]}
    if len(rows) != COUNT * len(PROFILES) or len(rows) != len(recorded["rows"]):
        raise ValueError("Missing or repeated Quality observations")
    return rows


def evaluate(
    plan_path,
    archive,
    weight,
    output,
    quality_reference=None,
    target_domains=None,
    repeat_bins=None,
):
    if repeat_bins is not None:
        import nafnet_refinement as refinement

        if repeat_bins.resolve() in {p.resolve() for p in (output, target_domains) if p}:
            raise ValueError("The repeat bins need a separate output")
        bins = {noise: {} for noise in PROFILES}
    if target_domains is not None and target_domains.resolve() == output.resolve():
        raise ValueError("The target-domain report needs its own output path")
    plan = json.loads(plan_path.read_text())
    # This immutable 512-source plan predates standalone checkpoint dispatch.
    # The published file hash binds all original sampling, noise, crop and exclusion records.
    bound_plan = (
        sha(plan_path) == "8c45a23cbe14c5b8bcede9860b000db01505f6931acef4d037dcb2878cba270c"
    )
    if (not bound_plan and plan["source_sha256"] != sha(Path(__file__))) or plan[
        "crop_archive_sha256"
    ] != sha(archive):
        raise ValueError("Plan, crops or evaluator changed")
    with np.load(archive) as bundle:
        images = bundle["crops"]
    if len(images) != COUNT or len({r["id"] for r in plan["rows"]}) != COUNT:
        raise ValueError("Missing or repeated sources")
    quality, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    cached = quality_rows(quality_reference, plan_path) if quality_reference else {}
    with safe_open(weight, framework="np") as checkpoint:
        architecture = (checkpoint.metadata() or {}).get("architecture")
    if architecture == "DirectCA":
        from evaluate_direct_ca import CanonicalAdapter

        model, _, _ = load_mode("direct-ca", weight, sha(weight))
        candidate = CanonicalAdapter(model)
    else:
        candidate, _ = load_candidate(weight)
    rows = []
    domain_rows = []
    with torch.inference_mode(), ieee_fp32():
        for i, (src, crop) in enumerate(zip(plan["rows"], images, strict=True)):
            if hashlib.sha256(crop.tobytes()).hexdigest() != src["crop_sha256"]:
                raise ValueError("Crop hash differs")
            rgb = (
                torch.tensor(crop.astype(np.float32), device="cuda").permute(2, 0, 1)[None] / 65535
            )
            inv = rgb.new_tensor(src["camera_inverse"])[None]
            wb = rgb.new_tensor(src["wb"])[None]
            matrix = inv.inverse()
            clean, gt = camera_pair(rgb * src["exposure"], inv, wb, reconstruct_highlights=True)
            colors = color_indices(src["pattern"], device="cuda")[None]
            sites = mosaic(clean, colors).clamp_min(0).expand(REPEATS, -1, -1, -1)
            for k, (noise, (shot, read)) in enumerate(PROFILES.items()):
                gen = torch.Generator(device="cuda").manual_seed(SEED + 3 * i + k)
                packed = (
                    torch.poisson(sites / shot, generator=gen) * shot
                    + torch.randn(sites.shape, device="cuda", generator=gen) * read**0.5
                )
                packed = (
                    (packed.clamp(-0.02, 1) + 0.02) / 1.02 * 65535
                ).round() / 65535 * 1.02 - 0.02
                variance = packed.clamp_min(0) * shot + read
                scores = {}
                domain_scores = {}
                observation_hash = hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest()
                if cached:
                    row = cached[src["id"], noise]
                    if row["observation_sha256"] != observation_hash:
                        raise ValueError("Frozen Quality evaluation used different Bayer samples")
                    scores["Quality"] = row["scores"]["Quality"]
                for name, model in (("Quality", quality), (weight.stem, candidate)):
                    # Replay each noise level on the first photograph to check the numerical policy.
                    if (
                        cached
                        and name == "Quality"
                        and i
                        and target_domains is None
                        and repeat_bins is None
                    ):
                        continue
                    model.set_noise(shot, read)
                    result = model(
                        packed,
                        variance,
                        colors.expand(REPEATS, -1),
                        wb.expand(REPEATS, -1),
                        matrix.expand(REPEATS, -1, -1),
                    )
                    observed = powers(result[..., 12:-12, 12:-12], gt[..., 12:-12, 12:-12])
                    if name in scores and any(
                        not np.isclose(v, scores[name][key], rtol=1e-6, atol=1e-12)
                        for key, v in observed.items()
                    ):
                        raise ValueError(
                            "Quality numerical replay differs from the bound reference"
                        )
                    scores[name] = observed
                    if repeat_bins is not None:
                        power = refinement.repeat_powers(result, clean, shot, read).double()
                        bins[noise][name] = bins[noise].get(name, 0) + power
                    if target_domains is not None:
                        from repeat_radiance_targets import score_domains

                        region = (..., slice(12, -12), slice(12, -12))
                        domain_scores[name] = score_domains(
                            result[region], clean[region], gt[region], wb, matrix, inv
                        )
                if target_domains is not None:
                    domain_rows.append(
                        {
                            "id": src["id"],
                            "noise": noise,
                            "observation_sha256": observation_hash,
                            "scores": domain_scores,
                        }
                    )
                rows.append(
                    {
                        "id": src["id"],
                        "noise": noise,
                        "scores": scores,
                        "observation_sha256": observation_hash,
                    }
                )
            if (i + 1) % 64 == 0:
                print(i + 1, flush=True)
    draws = np.random.default_rng(348174).integers(0, COUNT, (12000, COUNT))
    summary = {}
    for condition in PROFILES:
        subset = [r["scores"] for r in rows if r["noise"] == condition]
        summary[condition] = {}
        for key in ("total_snr_db", "repeat_snr_db"):
            base = np.array([r["Quality"][key] for r in subset])
            pred = np.array([r[weight.stem][key] for r in subset])
            d = pred - base
            boot = d[draws].mean(1)
            summary[condition][key] = {
                "quality_mean": float(base.mean()),
                "candidate_mean": float(pred.mean()),
                "mean_delta": float(d.mean()),
                "wins": int((d > 0).sum()),
                "paired_95pct": np.percentile(boot, [2.5, 97.5]).tolist(),
                "simultaneous_95pct": np.percentile(boot, [2.5 / 3, 100 - 2.5 / 3]).tolist(),
            }
    output.write_text(
        json.dumps(
            {
                "plan_sha256": sha(plan_path),
                "code_sha256": sha(Path(__file__)),
                "quality_sha256": MODES["quality"].sha256,
                **(
                    {"quality_reference_sha256": sha(quality_reference)}
                    if quality_reference
                    else {}
                ),
                "checkpoint_sha256": sha(weight),
                "sources": COUNT,
                "observations": COUNT * REPEATS * len(PROFILES),
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    if repeat_bins is not None:
        from bind_native_backbone_endpoint import publish

        publish(
            repeat_bins,
            {
                "checkpoint_sha256": sha(weight),
                "canonical_sha256": sha(output),
                "grouping_sha256": sha(Path(refinement.__file__)),
                "bins": [
                    f"{level}-{kind}"
                    for level in ("dark", "dim", "bright")
                    for kind in ("flat", "textured")
                ],
                "columns": ["pixels", "variance", "bias_squared_estimate", "mse"],
                "units": "Sums across pixels in physical camera RGB squared, averaged over channels",
                "sums": {
                    noise: {k: v.tolist() for k, v in row.items()} for noise, row in bins.items()
                },
            },
        )

    if target_domains is not None:
        from repeat_radiance_targets import paired_summary, provenance

        target_domains.write_text(
            json.dumps(
                {
                    "canonical_sha256": sha(output),
                    "plan_sha256": sha(plan_path),
                    "checkpoint_sha256": sha(weight),
                    "quality_sha256": MODES["quality"].sha256,
                    "definitions": provenance(),
                    "summary": paired_summary(domain_rows, weight.stem, PROFILES, draws),
                    "rows": domain_rows,
                },
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("prepare", "evaluate"):
        p = sub.add_parser(action)
        p.add_argument("plan", type=Path)
        p.add_argument("archive", type=Path)
        if action == "evaluate":
            p.add_argument("weight", type=Path)
            p.add_argument("output", type=Path)
            p.add_argument(
                "--quality-reference", type=Path, help="Reuse checksum-matched Quality observations"
            )
            p.add_argument(
                "--repeat-bins", type=Path, help="Sum repeat powers by brightness and texture"
            )
            p.add_argument(
                "--target-domains",
                type=Path,
                help="Also evaluate physical radiance and a common bounded rendering on all exposures",
            )
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.plan, args.archive)
    else:
        evaluate(
            args.plan,
            args.archive,
            args.weight,
            args.output,
            args.quality_reference,
            args.target_domains,
            args.repeat_bins,
        )
