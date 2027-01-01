"""Audit full427 errors by source and clean structure. Run from the repo with the canonical cache."""

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path("docs/results")
HARD = ("iso12800-prior", "shadows")
MODELS = {
    "Stage 2": "corpus-v2-optics-024000",
    "Directional": "directional-024000",
    "General28": "general28-012000",
    "Gentle28": "gentle28-012000",
    "Anchor28": "anchor28-012000",
    "Pairs28": "pairs28-012000",
}


def verified(record):
    data = Path(record["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Evidence changed at {record['path']}")
    return data


def key(row, sha):
    return row["condition"], row["id"], row["pattern"], sha


def summary(delta):
    return {"sources": len(delta), "mean_db": float(delta.mean()), "wins": int((delta > 0).sum())}


def paired(delta):
    draws = np.random.default_rng(39615).choice(delta, (10000, len(delta)))
    return {**summary(delta), "paired_95pct": np.percentile(draws.mean(1), [2.5, 97.5]).tolist()}


def main():
    path = ROOT / "full-corpus-long100k-primary-v1/primary.json"
    q = json.loads(path.read_bytes())
    arm = "scale-long100k"
    with tarfile.open(fileobj=io.BytesIO(verified(q["archive"]))) as archive:
        index = archive.extractfile("canonical-input-index.json").read()
        data = archive.extractfile("collector-result.json").read()
    assert hashlib.sha256(data).hexdigest() == q["archive_member_sha256"]["collector-result.json"]
    assert hashlib.sha256(index).hexdigest() == q["canonical_inputs"]["sha256"]
    photos = {r["batch"]: r for r in json.loads(index)["records"] if r["stage"] == "photo"}
    quality, structure = {}, {}
    for record in json.loads(data)["case_records"]:
        batch = json.loads(verified(record))
        if batch["stage"] != "photo":
            continue
        (variant,) = [v for v in batch["variants"] if v["arm"] == arm]
        meta = batch["canonical_arrays"]
        canonical = photos[batch["batch"]]
        context = canonical["context"]
        assert variant["checkpoint"]["sha256"] == q["models"][arm]["checkpoint"]["sha256"]
        assert canonical["arrays"]["sha256"] == meta["sha256"]
        assert [r["id"] for r in variant["rows"]] == context["ids"]
        for row in variant["rows"]:
            assert (
                row["pattern"] == context["pattern"]
                and row["condition"] == context["condition"]["name"]
            )
            if row["id"] not in q["source_averages"]:
                continue
            quality[key(row, meta["sha256"])] = row["metrics"]["srgb_psnr"]
        if variant["rows"][0]["condition"] not in HARD:
            continue
        # Clean target grouping for diagnosis only. No access during inference.
        with np.load(io.BytesIO(verified(meta))) as f:
            green = np.sqrt(np.maximum(0, f["target"][:, 1]))
        gradient = sum(np.abs(np.diff(green, axis=i)).mean((1, 2)) for i in (1, 2)) / 2
        for row, value in zip(variant["rows"], gradient, strict=True):
            if row["id"] not in q["source_averages"]:
                continue
            structure[key(row, meta["sha256"])] = float(value)

    assert len(quality) == 427 * 7 * 4 and len(structure) == 427 * 2 * 4
    conditions = sorted(q["per_condition_srgb_PSNR"])
    groups = {c: sorted(k for k in quality if k[0] == c) for c in conditions}
    for keys in groups.values():
        assert [k[1] for k in keys] == [s for s in sorted(q["source_averages"]) for _ in range(4)]

    def means(values, c):
        return np.array([values[k] for k in groups[c]]).reshape(427, 4).mean(1)

    for c in conditions:
        assert abs(means(quality, c).mean() - q["per_condition_srgb_PSNR"][c][arm]) < 1e-6
    actual = np.mean([means(quality, c) for c in conditions], axis=0)
    expected = [v[arm]["srgb_psnr"] for _, v in sorted(q["source_averages"].items())]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    quartiles = {c: np.array_split(means(structure, c).argsort(), 4) for c in HARD}
    result = {
        "quality_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "quality_checkpoint": q["models"][arm]["checkpoint"]["sha256"],
        "canonical": q["canonical_inputs"]["sha256"],
        "grouping": "Average four CFA values per source. Quartiles of mean absolute horizontal and vertical differences of square-root target green, low to high, per condition.",
        "models": {},
    }
    gaps = {}
    for name, suffix in MODELS.items():
        root = ROOT / ("native-nafnet-" + suffix)
        primary = json.loads((root / "primary.json").read_bytes())
        assert primary["canonical_sha256"] == result["canonical"]
        rows = verified(
            {"path": root / "primary-rows.jsonl.gz", "sha256": primary["observations_sha256"]}
        )
        values = {
            key(r, r["input_sha256"]): r["metrics"]["srgb_psnr"]
            for r in map(json.loads, gzip.decompress(rows).splitlines())
            if r["stage"] == "photo"
        }
        assert values.keys() == quality.keys()
        assert abs(np.mean(list(values.values())) - primary["means"]["photo"]) < 1e-6
        delta = {c: means(values, c) - means(quality, c) for c in conditions}
        gaps[name] = delta
        result["models"][name] = {
            "checkpoint": primary["checkpoint"]["sha256"],
            "rows": primary["observations_sha256"],
            "vs_quality": {c: paired(d) for c, d in delta.items()},
            "quartiles_vs_quality": {
                c: [summary(delta[c][idx]) for idx in quartiles[c]] for c in HARD
            },
            "matching_quality_on_two_conditions_only_db": primary["means"]["photo"]
            - sum(delta[c].mean() for c in HARD) / 7,
        }
    result["gentle_vs_general"] = {
        c: paired(gaps["Gentle28"][c] - gaps["General28"][c]) for c in conditions
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
