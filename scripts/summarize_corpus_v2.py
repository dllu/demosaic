"""Describe the published photo population and sampling mix using measured source data."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from corpus_v2_queue import ROOT, database, sha


def resolution(w, h):
    mp = w * h / 1e6
    return next(
        (
            label
            for upper, label in [(6, "<6"), (8, "6–8"), (12, "8–12"), (20, "12–20"), (36, "20–36")]
            if mp < upper
        ),
        "≥36",
    )


def describe(snapshot, db, *, evidence=None):
    counts = collections.defaultdict(collections.Counter)
    mass = collections.defaultdict(collections.Counter)
    metrics = collections.defaultdict(list)
    manifest = snapshot / "manifest.jsonl"
    ref = json.loads((snapshot / "receipt.json").read_text())
    if sha(manifest) != ref["files"]["manifest.jsonl"]:
        raise ValueError("Snapshot has changed")
    with manifest.open() as f:
        for line in f:
            r = json.loads(line)
            row = db.execute(
                "select outcome,metadata,author from jobs where id=?", (r["id"],)
            ).fetchone()
            out = json.loads(row["outcome"])
            if out["cache_sha256"] != r["cache_sha256"]:
                raise ValueError("Cache recipe differs")
            meta = json.loads(row["metadata"])
            exif = out["exif"]
            if evidence is not None:
                review = db.execute(
                    """select c.neighbour,c.neighbour_pool,c.cosine,c.withheld,
                    m.utc,m.decision,m.categories from content c join media_review m using(id)
                    where c.id=?""",
                    (r["id"],),
                ).fetchone()
                if not review or review["withheld"] or review["decision"] != "eligible":
                    raise ValueError("Incomplete final source admission")
                record = {
                    "id": r["id"],
                    "source_sha256": out["source_sha256"],
                    "cache_sha256": out["cache_sha256"],
                    "recipe": out["version"],
                    "bits": out["bits"],
                    "exif": {k: v for k, v in exif.items() if k != "gps"},
                    "measurements": out["metrics"],
                    "flags": out["soft"],
                    "hamming": out["hamming"],
                    "nearest_heldout": out["nearest_heldout"],
                    "semantic_neighbour": review["neighbour"],
                    "semantic_pool": review["neighbour_pool"],
                    "semantic_cosine": review["cosine"],
                    "commons_verified_utc": review["utc"],
                    "commons_categories": json.loads(review["categories"]),
                }
                evidence.write(
                    (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                )
            iso = exif["iso"]
            if isinstance(iso, list):
                iso = iso[0] if iso else None
            values = {
                "source_pool": r["source_pool"],
                "original_megapixels": resolution(r["width"], r["height"]),
                "binned_short_side": "512–767"
                if min(r["shape"][:2]) < 768
                else "768–1023"
                if min(r["shape"][:2]) < 1024
                else "≥1024",
                "capture_year": str(exif.get("day") or "missing")[:4]
                if exif.get("day")
                else "missing",
                "upload_year": meta["image_timestamp"][:4],
                "camera_make": str(exif.get("make") or "missing").strip().casefold(),
                "iso": "missing"
                if not isinstance(iso, (int, float)) or iso <= 0
                else "≤200"
                if iso <= 200
                else "201–800"
                if iso <= 800
                else ">800",
                "tier": "rescreened old train" if meta.get("previous_cache") else "new to corpus",
                "original_bits_per_channel": str(out["bits"]),
                "source_category": r["category"] or "Commons QI",
            }
            for key, value in values.items():
                counts[key][value] += 1
                mass[key][value] += r["sampling_probability"]
            for field in (
                "noise_y",
                "noise_c",
                "binned_noise_y",
                "binned_noise_c",
                "ca_px",
                "overshoot_p90",
                "white",
                "black",
                "sharpness_p90",
            ):
                v = out["metrics"][field]
                if v is not None:
                    metrics[field].append(v)
            for flag in out["soft"]:
                counts["sampling_penalty_reasons"][flag] += 1
    return {
        "snapshot": ref["snapshot"],
        "manifest_sha256": ref["files"]["manifest.jsonl"],
        "photos": ref["photos"],
        "authors": ref["authors"],
        "effective_sample_size": ref["effective_sample_size"],
        "top_ten_author_probability": ref["top_ten_author_share"],
        "counts": counts,
        "sampling_probability_mass": mass,
        "per_image_measurements": {
            key: {"available": len(v), "p10_p50_p90": np.quantile(v, [0.1, 0.5, 0.9]).tolist()}
            for key, v in metrics.items()
        },
        "interpretation": "Counts and quantiles describe admitted sources. Category names describe acquisition routes, not inferred demographic identity. Effective sample size is calculated from the actual training draw probabilities. Flat-patch noise estimates can include real scene texture.",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    args = ap.parse_args()
    print(
        json.dumps(
            describe(args.snapshot, database(ROOT)), ensure_ascii=False, indent=2, allow_nan=False
        )
    )
