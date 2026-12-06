"""Bind wide natural texture and control patches to the training-only photo manifest."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from fixed_qualitative import sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("ranking", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--count", type=int, default=1024)
    ap.add_argument("--side", type=int, default=768)
    args = ap.parse_args()
    if args.count % 16 or args.count <= 0 or args.side < 300 or args.side % 16:
        ap.error("Use a positive multiple of 16 sources and a sensor-compatible context size")
    manifest = Path(json.loads(Path("configs/ca-corpus.json").read_text())["manifest"])
    recipe = json.loads((args.ranking / "recipe.json").read_text())
    index = json.loads((args.bank / "bank.json").read_text())
    if recipe["bank"] != sha(args.bank / "bank.json") or recipe["manifest"] != sha(manifest):
        raise ValueError("Ranking and frozen source files differ")
    sources = {v["id"]: v for v in map(json.loads, manifest.open()) if v["split"] == "train"}
    rows = []
    for shard in index["shards"]:
        data = json.loads((args.ranking / (Path(shard["file"]).stem + ".json")).read_text())
        if shard != data["shard"]:
            raise ValueError("Ranked shard differs from training bank")
        rows.extend(dict(v, file=shard["file"]) for v in data["rows"])
    if len(rows) != len(sources) or {v["id"] for v in rows} != set(sources):
        raise ValueError("Expected exactly one crop for every training photograph")
    scores = np.array([v["strength"] for v in rows])
    ac = np.array([v["ac_rms"] for v in rows])
    crossed = (scores[:, 1] > np.quantile(scores[:, 1], 0.975)) & (ac > 0.002)
    single = (scores[:, 0] > np.quantile(scores[:, 0], 0.975)) & ~crossed & (ac > 0.002)
    control = scores[:, 0] < np.quantile(scores[:, 0], 0.48)
    rng = np.random.default_rng(626498)
    pools = {
        k: iter(rng.permutation(np.flatnonzero(v)))
        for k, v in (("multiple", crossed), ("single", single), ("control", control))
    }
    args.output.mkdir(exist_ok=True, parents=True)
    spec = {
        "ranking": sha(args.ranking / "recipe.json"),
        "manifest": sha(manifest),
        "bank": recipe["bank"],
        "source": sha(Path(__file__)),
        "side": args.side,
        "count": args.count,
    }
    cfg = args.output / "selection.json"
    if cfg.exists() and json.loads(cfg.read_text()) != spec:
        raise ValueError("Output directory contains a different selection")
    cfg.write_text(json.dumps(spec, indent=2) + "\n")
    shards = []
    collection = []
    for first in range(0, args.count, 16):
        metadata = []
        pictures = []
        for n in range(16):
            group = ("multiple", "single", "multiple", "control")[n % 4]
            for item in pools[group]:
                v = rows[item]
                entry = sources[v["id"]]
                path = manifest.parent / entry["cache"]
                original = np.load(path, mmap_mode="r")
                if min(original.shape[:2]) < args.side:
                    continue
                if sha(path) != entry["cache_sha256"]:
                    raise ValueError(f"Source pixels changed for {v['id']}")
                seed = int.from_bytes(
                    hashlib.sha256(f"scene/{index['bank']}/{v['id']}".encode()).digest()[:8],
                    "little",
                )
                pos = np.random.default_rng(seed)
                side = index["side"]
                y, x = [int(pos.integers(t - side + 1)) for t in original.shape[:2]]
                block = np.load(args.bank / v["file"], mmap_mode="r")[v["offset"]]
                if not np.array_equal(block, original[y : y + side, x : x + side]):
                    raise ValueError("Ranked crop does not match original coordinates")
                h, w = original.shape[:2]
                top = min(max(0, y + (side - args.side) // 2), h - args.side)
                left = min(max(0, x + (side - args.side) // 2), w - args.side)
                pictures.append(
                    np.array(original[top : top + args.side, left : left + args.side], copy=True)
                )
                metadata.append(
                    {
                        "id": v["id"],
                        "source_sha256": entry["cache_sha256"],
                        "roi": [left, top, args.side, args.side],
                        "measured_roi": [x, y, side, side],
                        "group": group,
                        "strength": v["strength"],
                        "frequency": v["frequency"],
                    }
                )
                break
            else:
                raise ValueError(f"Insufficient native-resolution sources in {group}")
        path = args.output / f"{first:06d}.npy"
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as temp:
                np.save(temp, np.stack(pictures))
            Path(temp.name).replace(path)
        else:
            stored = np.load(path, mmap_mode="r")
            if not all(np.array_equal(a, b) for a, b in zip(stored, pictures, strict=True)):
                raise ValueError("Previously staged pixels differ")
        shards.append({"file": path.name, "count": len(pictures), "sha256": sha(path)})
        collection.extend(metadata)
    record = args.output / "sources.json"
    record.write_text(json.dumps(collection, separators=(",", ":")) + "\n")
    (args.output / "index.json").write_text(
        json.dumps(dict(**spec, sources_sha256=sha(record), shards=shards), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
