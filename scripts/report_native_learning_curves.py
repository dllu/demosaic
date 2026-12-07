"""Bind development checkpoints to the same Quality and circular-pupil observations."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from itertools import islice
from math import fsum
from pathlib import Path

import numpy as np
from benchmark_sensor_backbones import ROOT, digest
from evaluate_packed_research import CANONICAL, INDEX_SHA
from preview_native_backbone import selected_records
from safetensors import safe_open

LEARNERS = {
    "nafnet": "NAFNet",
    "xrestormer": "X-Restormer",
    "nafx": "NAF-X",
    "nafx-warm": "NAF-X warm",
    "nafnet-warm": "NAFNet warm",
    "xrestormer-warm": "X-Restormer warm",
    "nafx-two": "NAF-X two blocks",
    "nafnet-asinh": "NAFNet asinh",
}


def checked(ref):
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Evidence changed: {path}")
    return json.loads(path.read_text())


def photo_timings(directory, step):
    """Time complete 192px photo updates inside warmed optimizer segments."""
    starts = {
        json.loads(line)["from"] for line in (directory / "segments.jsonl").read_text().splitlines()
    }
    # CUDA warmup at each resume and the periodic 250-update checkpoint write
    # are excluded. The timer includes data draws, AdamW and EMA.
    starts.add(0)
    times = defaultdict(list)
    previous = 0
    start = 0
    prefix = hashlib.sha256()
    with (directory / "updates.jsonl").open("rb") as log:
        for index, line in enumerate(islice(log, step), 1):
            row = json.loads(line)
            if row["step"] != index:
                raise ValueError(f"Noncontiguous optimizer history at {directory}:{index}")
            prefix.update(line)
            if index - 1 in starts:
                start = index - 1
            seconds = row["active_seconds"] - previous
            previous = row["active_seconds"]
            if (
                index > start + 5
                and (index - 1) % 250
                and row["domain"] == "photo"
                and row["patch"] == [192, 192]
            ):
                if seconds <= 0:
                    raise ValueError("Nonmonotone active optimizer time")
                times[row.get("forward_batch", 4)].append(seconds)
    return {
        "through_update": step,
        "updates_prefix_sha256": prefix.hexdigest(),
        "by_forward_batch": {
            str(group): {
                "photo_updates": len(values),
                "median_seconds": float(np.median(values)),
                "p25_p75_seconds": np.percentile(values, [25, 75]).tolist(),
            }
            for group, values in times.items()
        },
    }


def head_progress(path, step):
    """Measure the exported EMA head and the LR budget actually consumed by AdamW."""
    with safe_open(path, framework="numpy") as weights:
        metadata = weights.metadata()
        if metadata["weights"] != "EMA" or int(metadata["step"]) != step:
            raise ValueError(f"Unexpected weight export {path}")
        family = metadata["backbone"]
        name = "backbone.ending.weight" if family == "nafnet" else "backbone.output.weight"
        rgb = weights.get_tensor(name).astype(np.float64)
    rates = defaultdict(list)
    grad_norms, clip_multipliers = [], []
    digest_log = hashlib.sha256()
    with (path.parent / "updates.jsonl").open("rb") as log:
        for index, line in enumerate(islice(log, step), 1):
            row = json.loads(line)
            if row["step"] != index:
                raise ValueError(f"Noncontiguous optimizer history at {path}:{index}")
            digest_log.update(line)
            grad_norms.append(row["grad_norm"])
            clip_multipliers.append(row["clip"])
            for group, lr in row.get("group_lr", {"all": row["lr"]}).items():
                rates[group].append(lr)
    if not rates or any(len(values) != step for values in rates.values()):
        raise ValueError(f"Incomplete optimizer history for {path}")
    return {
        "head": name,
        "ema_rgb_weight_rms": np.sqrt(np.mean(rgb**2)),
        "per_output_rms": np.sqrt(np.mean(rgb**2, axis=(1, 2, 3))).tolist(),
        "summed_learning_rates": {group: fsum(values) for group, values in rates.items()},
        "median_unclipped_grad_norm": float(np.median(grad_norms)),
        "fraction_clipped_below_0.2": float(np.mean(np.asarray(clip_multipliers) < 0.2)),
        "updates_prefix_sha256": digest_log.hexdigest(),
        "photo_update_timing": photo_timings(path.parent, step),
    }


def quality_scores():
    publication = Path("docs/results/full-corpus-long100k-primary-v1/primary.json")
    q = json.loads(publication.read_text())
    if q["canonical_inputs"]["sha256"] != INDEX_SHA or digest(CANONICAL) != INDEX_SHA:
        raise ValueError("Different canonical observations")
    cases = {Path(r["path"]).parent.name: r for r in checked(q["source_result"])["case_records"]}
    scores = {}
    for selection in selected_records(json.loads(CANONICAL.read_text())["records"]):
        case = checked(cases[f"{selection['stage']}-{selection['batch']:05d}"])
        if case["canonical_arrays"]["sha256"] != selection["arrays"]["sha256"]:
            raise ValueError("Quality observations differ")
        variant = next(v for v in case["variants"] if v["arm"] == "scale-long100k")
        if variant["checkpoint"] != q["models"]["scale-long100k"]["checkpoint"]:
            raise ValueError("Wrong reference weights")
        metric = "srgb_psnr" if selection["stage"] == "photo" else "sensor_psnr"
        for row in variant["rows"]:
            scores[selection["arrays"]["sha256"], row["id"]] = row["metrics"][metric]
    return scores, digest(publication)


def matched_photos(observations):
    pairs = (
        ("nafx", "nafx-warm"),
        ("nafnet", "nafnet-warm"),
        ("xrestormer", "xrestormer-warm"),
        ("nafx-warm", "nafx-two"),
        ("nafnet-warm", "nafnet-asinh"),
    )
    result = []
    for (name, step), rows in observations.items():
        for reference, candidate in pairs:
            if name != candidate or (reference, step) not in observations:
                continue
            groups = defaultdict(list)
            for r, c in zip(observations[reference, step], rows, strict=True):
                if (r["id"], r["input_sha256"]) != (c["id"], c["input_sha256"]):
                    raise ValueError("Mismatched observations in paired development comparison")
                if r["stage"] == "photo" and r["condition"] not in ("adc-only", "highlights"):
                    groups[r["id"]].append(c["candidate"] - r["candidate"])
            if len(groups) != 16 or any(len(g) != 5 for g in groups.values()):
                raise ValueError("Incomplete ordinary photo conditions")
            values = np.asarray([np.mean(g) for g in groups.values()])
            samples = np.random.default_rng(68154329).choice(values, (20000, len(values)))
            result.append(
                {
                    "reference": reference,
                    "candidate": candidate,
                    "step": step,
                    "mean_delta_db": float(values.mean()),
                    "improved_photos": int((values > 0).sum()),
                    "paired_95_percent_interval_db": np.percentile(
                        samples.mean(1), [2.5, 97.5]
                    ).tolist(),
                }
            )
    return result


def plot(checkpoints, starts, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True, layout="constrained")
    fig.suptitle("Ordinary noisy photos · 16 held-out images, five conditions")
    for ax, field, scale, xlabel in zip(
        axes,
        ("step", "active_seconds"),
        (1, 3600),
        ("Optimizer updates", "Active training hours"),
        strict=True,
    ):
        for family, title in LEARNERS.items():
            rows = sorted(
                (r for r in checkpoints if r["family"] == family), key=lambda r: r["step"]
            )
            if not rows and family not in starts:
                continue
            x = [r[field] / scale for r in rows]
            y = [r["summary"]["ordinary"]["candidate"] for r in rows]
            if family in starts:
                x.insert(0, 0)
                y.insert(0, starts[family]["ordinary_db"])
            ax.plot(x, y, "o-", markersize=3.5, label=title)
        reference = checkpoints[0]["summary"]["ordinary"]
        ax.axhline(
            reference["circular_pupil"], color="#873358", linewidth=1.2, label="Circular-pupil"
        )
        ax.axhline(
            reference["quality"], color="#555555", linewidth=1.2, linestyle="--", label="Quality"
        )
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("sRGB PSNR (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    tmp = destination.with_suffix(".tmp")
    fig.savefig(tmp, format="png", dpi=145)
    plt.close(fig)
    tmp.replace(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    quality, quality_receipt = quality_scores()
    results = []
    observations = {}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    control = a.output.parent / "zero-head-control.json"
    anchor = json.loads(control.read_text()) if control.is_file() else None
    if anchor is not None and (
        anchor["canonical"] != INDEX_SHA or anchor["intervention"] != "zero RGB residual head"
    ):
        raise ValueError("Anchor is not the common starting prediction")
    starts = {}
    if anchor is not None:
        for family in ("xrestormer", "nafx", "nafnet"):
            starts[family] = {
                "receipt": control.name,
                "sha256": digest(control),
                "ordinary_db": anchor["summary"]["ordinary"]["candidate"],
            }
    for family in LEARNERS:
        recipe_path = ROOT / family / "recipe.json"
        if recipe_path.exists():
            recipe = json.loads(recipe_path.read_text())
            if "headfit_sha256" in recipe:
                stem = f"{recipe['family']}-{recipe['naf_tail']}"
                path = a.output.parent / f"{stem}-calibrated-start.json"
                if path.exists():
                    initial = json.loads(path.read_text())
                    binding = initial["checkpoint"]
                    if (
                        binding["step"] != 0
                        or binding["loaded_sha256"] != recipe["donor"]
                        or binding["calibration_sha256"] != recipe["headfit_sha256"]
                        or binding["head_sha256"] != recipe["head_weight_sha256"]
                        or initial["canonical"] != INDEX_SHA
                        or initial["intervention"]
                        != "training-only calibrated RGB residual before optimizer updates"
                    ):
                        raise ValueError(f"Different warm initialization for {family}")
                    starts[family] = {
                        "receipt": path.name,
                        "sha256": digest(path),
                        "ordinary_db": initial["summary"]["ordinary"]["candidate"],
                    }
        for path in sorted((ROOT / family).glob("preview-*.json")):
            preview = json.loads(path.read_text())
            step = preview["checkpoint"]["step"]
            receipt_path = path.parent / f"{family}-{step:06d}.json"
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt["sha256"] != preview["checkpoint"]["loaded_sha256"]
                or digest(path.parent / receipt["checkpoint"]) != receipt["sha256"]
                or preview["canonical"] != INDEX_SHA
                or preview.get("intervention") is not None
            ):
                raise ValueError(f"Checkpoint mismatch: {path}")
            if anchor is not None and (
                [(r["input_sha256"], r["id"]) for r in anchor["rows"]]
                != [(r["input_sha256"], r["id"]) for r in preview["rows"]]
            ):
                raise ValueError("Anchor and candidate observations differ")
            publication = a.output.parent / f"{family}-{path.name}"
            if publication.exists():
                if digest(publication) != digest(path):
                    raise ValueError(f"Published development observations changed: {publication}")
            else:
                tmp = publication.with_suffix(".tmp")
                shutil.copyfile(path, tmp)
                tmp.replace(publication)
            buckets = defaultdict(list)
            for row in preview["rows"]:
                key = row["stage"]
                if key == "photo":
                    key = (
                        row["condition"]
                        if row["condition"] in ("adc-only", "highlights")
                        else "ordinary"
                    )
                buckets[key].append(
                    (
                        row["candidate"],
                        row["circular_pupil"],
                        quality[row["input_sha256"], row["id"]],
                    )
                )
            grouped = {}
            observations[family, step] = preview["rows"]
            for group, values in buckets.items():
                candidate, circular, baseline = np.mean(values, axis=0)
                grouped[group] = {
                    "count": len(values),
                    "candidate": candidate,
                    "circular_pupil": circular,
                    "quality": baseline,
                    "delta_vs_quality": candidate - baseline,
                    "delta_vs_circular": candidate - circular,
                }
            results.append(
                {
                    "family": family,
                    "step": step,
                    "examples": receipt["examples"],
                    "active_seconds": receipt["active_seconds"],
                    "checkpoint": receipt["sha256"],
                    "optimizer": head_progress(path.parent / receipt["checkpoint"], step),
                    "preview_sha256": digest(path),
                    "observations": publication.name,
                    "summary": grouped,
                }
            )
    if not results:
        p.error("No verified native-backbone checkpoints")
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "scope": "16-photo development subset and one exposure per camera scene",
                "canonical": INDEX_SHA,
                "quality_publication": quality_receipt,
                "source": digest(__file__),
                "zero_head_control_sha256": digest(control) if anchor is not None else None,
                "optimizer_starts": starts,
                "checkpoints": results,
                "matched_ordinary_photos": matched_photos(observations),
                "paired_interval_method": "20,000 source-level percentile bootstrap replicates, seed 68154329. Each source averages its five frozen noisy conditions.",
            },
            indent=2,
        )
        + "\n"
    )
    tmp.replace(a.output)
    plot(results, starts, a.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
