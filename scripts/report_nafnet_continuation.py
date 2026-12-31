"""Write a numerical endpoint report and native viewing sheet for the NAFNet queue."""

import argparse
from pathlib import Path

from benchmark_sensor_backbones import digest
from nafnet_continuation_data import read


def report(ck, out):
    training, primary, fixed = [
        read(out / name) for name in ("training.json", "primary.json", "fixed-run.json")
    ]
    sha = digest(ck)
    scores = read(out / "paired-primary.json")["endpoints"][out.name]
    triplets = read(out / "triplets.json")
    if (
        training["checkpoint_sha256"] != sha
        or fixed["checkpoint_sha256"] != sha
        or scores["checkpoint"]["sha256"] != sha
        or primary["checkpoint"]["sha256"] != sha
        or digest(out / "primary-rows.jsonl.gz") != primary["observations_sha256"]
        or len(fixed["cases"]) != 37
    ):
        raise ValueError("Endpoint identity or panel coverage differs")
    recipe = training["recipe"]
    against = scores["against_quality"]
    relative = scores.get("against_parent", scores.get("against_reference"))
    comparator = scores.get("parent", scores.get("comparison_reference"))
    hours = training["training_seconds"] / 3600
    lines = [
        f"# {ck.stem}",
        "",
        (
            f"The {training['step']:,}-update EMA used {training['examples']:,} examples in {hours:.2f} active training hours. "
            f"The separate primary evaluation took {primary['seconds'] / 60:.1f} minutes. Checkpoint SHA256 `{sha}`."
        ),
        "",
        f"The photo manifest SHA256 is `{recipe['sources']['photo']}`. "
        + (
            f"The immediate parent is `{recipe['parent_run']}` at {recipe['parent_step']:,} updates, SHA256 "
            f"`{recipe['parent_ema_sha256']}`."
            if "parent_run" in recipe
            else f"The RGB initialization traces to donor `{recipe['donor']}`."
        ),
        "",
        "## Matched numerical panels",
        "",
        f"| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs {comparator} (dB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    if not training["full_schedule_complete"]:
        lines[2:2] = [
            f"Intermediate EMA from a {training['planned_optimizer_updates']:,}-update schedule.",
            "",
        ]
    for key, title in (
        ("photo", "427 photos"),
        ("known", "Known cameras"),
        ("unseen", "Unseen cameras"),
    ):
        r = against[key]
        lo, hi = r["paired_95pct"]
        lines.append(
            f"| {title} | {primary['means'][key]:.3f} | {r['mean_delta_db']:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}] | {r['wins']}/{r['units']} | {relative[key]['mean_delta_db']:+.3f} |"
        )
    conditions = scores["condition_deltas_vs_quality"]
    ordinary = [v for k, v in conditions.items() if k not in ("adc-only", "highlights")]
    if len(conditions) != 7 or len(ordinary) != 5:
        raise ValueError("Expected all seven canonical noise conditions")
    lines += [
        "",
        (
            f"The five ordinary-noise conditions average {sum(ordinary) / 5:+.3f} dB versus Quality. "
            "The full427 result above includes ADC-only and highlights."
        ),
        "",
        "| Photo condition | Δ vs Quality (dB) |",
        "| --- | ---: |",
    ]
    lines += [f"| {k} | {v:+.3f} |" for k, v in conditions.items()]
    lines += [
        "",
        (
            "[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) "
            "· [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)"
        ),
        "",
        "## Native comparisons",
        "",
        "Rendering is complete. Visual inspection is pending.",
        "",
        (
            "The following native crops use exact integrated synthetic sensor targets. "
            "The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references."
        ),
        "",
    ]
    for row in triplets["rows"]:
        if row["checkpoint_sha256"] != sha or digest(out / row["image"]) != row["sha256"]:
            raise ValueError("Wrong triplet binding")
        lines += [
            f"![Native noisy, restored and exact reference]({row['image']})",
            "",
            (
                f"Source `{row['source_id']}`, detector ROI `{row['detector_xywh']}`, "
                f"{row['pattern']}, shot {row['noise']['shot']:.4g}, read variance {row['noise']['read']:.4g}, "
                f"display {row['display_ev']:+g} EV."
            ),
            "",
        ]
    lines += [
        (
            "[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · "
            "[Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · "
            "[Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · "
            "[IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · "
            "[Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)"
        ),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ck = ap.parse_args().checkpoint
    out = Path("docs/results") / ("native-" + ck.stem)
    content = report(ck, out)
    path = out / "report.md"
    # Keep notes already written by the reviewer on later supervisor restarts.
    if not path.exists():
        tmp = out / ".report.md.tmp"
        tmp.write_text(content)
        tmp.replace(path)
