"""Materialize one resumable epoch of CA/noise observations and exact aligned targets."""

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from demosaic import ca_data, cfa, data, lateral_ca, noise, scene_data
from demosaic.ca_data import CACorpus


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/ca-corpus.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    manifest = root / cfg["manifest"]
    if sha(manifest) != cfg["manifest_sha256"]:
        raise ValueError("CA source manifest hash mismatch")
    corpus = CACorpus(manifest, size=cfg["size"], epoch=cfg["epoch"], seed=cfg["seed"])
    assert len(corpus) == cfg["train_sources"]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    recipe = {
        "config": cfg,
        "code": {
            m.__name__: sha(m.__file__) for m in (ca_data, lateral_ca, scene_data, noise, data, cfa)
        },
    }
    signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    # The shard includes its own rows and provenance in one atomic rename.
    torch.set_num_threads(1)
    counts = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(corpus), 256):
            final = out / f"{start:06}.npz"
            ids = [row[0] for row in corpus.rows[start : start + 256]]
            if not final.exists():
                batch = list(pool.map(corpus.__getitem__, range(start, start + len(ids))))
                arrays = {k: np.stack([r.pop(k).numpy() for r in batch]) for k in ("raw", "target")}
                with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
                    np.savez(f, **arrays, rows=json.dumps(batch), signature=signature)
                    staging = f.name
                os.replace(staging, final)
            with np.load(final, allow_pickle=False) as shard:
                if (
                    str(shard["signature"]) != signature
                    or [r["source_id"] for r in json.loads(str(shard["rows"]))] != ids
                ):
                    raise ValueError(f"Incompatible shard {final}")
            counts.append({"file": final.name, "sha256": sha(final), "sources": len(ids)})
            if len(counts) % 20 == 0:
                print(f"Verified {start + len(ids)}/{len(corpus)}", flush=True)
    receipt = {"recipe": recipe, "distinct_sources": len(corpus), "shards": counts}
    (out / "epoch.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
