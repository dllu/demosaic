"""Check source identity across training, the two optical studies and the standard panels."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def summarize(values, rng):
    x = np.asarray(values)
    samples = rng.integers(x.size, size=(15000, x.size))
    return {"n": x.size, "mean_db": float(x.mean()), "source_paired_95pct": np.quantile(x[samples].mean(1), [0.025, 0.975]).tolist()}


def main():
    output = Path(__file__).resolve().parent
    results = output.parent
    config = load(Path("configs/ca-corpus.json"))
    manifest = Path(config["manifest"])
    assert sha(manifest) == config["manifest_sha256"]
    entries = [json.loads(line) for line in manifest.open()]
    trained = {r["cache_sha256"] for r in entries if r["split"] == "train"}
    ids = {r["id"]: r["cache_sha256"] for r in entries}
    material = Path(".cache/unified-v10/photographic-materials/native-bank/sources.json")
    material_hashes = {r["source_sha256"] for r in load(material)}
    photo = results / "full-corpus-long100k-primary-v1/primary.json"
    ordinary_hashes = {ids[i] for i in load(photo)["source_averages"]}
    repeats = results / "spectral-ca-boundary-v1/confirm-snr-plan.json"
    repeat_hashes = {r["source_sha256"] for r in load(repeats)["rows"]}
    paths = [output / "validation-bayer-rows.json.gz", output / "optics-transfer/rank-validation-rows.json.gz"]
    rows, ranked = map(load, paths)
    panels = [{r["cache_sha256"] for r in rows}, {r["source"] for r in ranked}]
    assert len(panels[0]) == 96 and len(panels[1]) == 56 and panels[0].isdisjoint(panels[1])
    assert all(group.isdisjoint(trained | material_hashes) for group in panels)
    assert all(ids[r["id"]] == r["cache_sha256"] for r in rows)
    assert all(ids[r["id"]] == r["source"] for r in ranked)
    other = ordinary_hashes | repeat_hashes
    rng = np.random.default_rng(671224)
    survivors = [r for r in rows if r["cache_sha256"] not in other]
    parent = "circular-pupil-576"
    cfa = "cfa-joint-6000"
    cfa_gain = [10 * np.log10(r["models"][parent]["sensor"][0] / r["models"][cfa]["sensor"][0]) for r in survivors]
    sensitivity = {"crossed_bayer_sensor": summarize(cfa_gain, rng)}
    for target in ["soft", "sharp"]:
        keep = [r["scores"] for r in ranked if r["target"] == target and r["source"] not in other]
        change = [v["4-unconditional"]["sensor_psnr"] - v["parent"]["sensor_psnr"] for v in keep]
        sensitivity["fixed_rank4_" + target] = summarize(change, rng)
    record = {
        "source_bindings": {str(p): sha(p) for p in [manifest, material, photo, repeats, *paths]},
        "program_sha256": sha(Path(__file__)),
        "training_cache_hashes": len(trained),
        "material_cache_hashes": len(material_hashes),
        "overlap_by_pixel_sha256": [
            {"sources": len(group), "training": len(group & trained), "materials": len(group & material_hashes),
             "standard_photo": len(group & ordinary_hashes), "standard_repeats": len(group & repeat_hashes),
             "standard_either": len(group & other)}
            for group in panels
        ],
        "mutual_overlap": len(panels[0] & panels[1]),
        "exclude_both_standard_panels": sensitivity,
    }
    (output / "validation-source-independence.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
