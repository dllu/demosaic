"""Seeded random access to native patches from a frozen weighted photo manifest."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from corpus_v2_queue import sha


class CorpusPhotos:
    def __init__(self, snapshot, seed=20261207):
        self.root = Path(snapshot)
        receipt = json.loads((self.root / "receipt.json").read_text())
        manifest = self.root / "manifest.jsonl"
        if sha(manifest) != receipt["files"]["manifest.jsonl"]:
            raise ValueError("Photo manifest changed")
        self.manifest_sha256 = receipt["files"]["manifest.jsonl"]
        with manifest.open() as f:
            self.rows = list(map(json.loads, f))
        if (
            not self.rows
            or len(self.rows) != receipt["photos"]
            or len({r["id"] for r in self.rows}) != len(self.rows)
        ):
            raise ValueError("Unexpected source identities")
        if any(
            r["split"] != "train" or r["color_space"] != "linear-sRGB" or r["dtype"] != "uint16"
            for r in self.rows
        ):
            raise ValueError("Expected train-only linear RGB16 sources")
        probabilities = np.array([r["sampling_probability"] for r in self.rows], dtype=np.float64)
        if (
            not np.all(np.isfinite(probabilities))
            or np.any(probabilities <= 0)
            or not np.isclose(probabilities.sum(), 1)
        ):
            raise ValueError("Invalid source probabilities")
        self.cdf = np.cumsum(probabilities / probabilities.sum())
        self.cdf[-1] = 1.0
        self.seed = seed
        self.verified = {}
        self._eligible = {}

    def draw(self, position, size, *, redraw_small=False):
        if position < 0 or size < 1:
            raise ValueError("Invalid sample index or patch size")
        # Stateless keyed draws allow independent loader workers and exact replay
        # after a partial batch, without depending on the number of workers.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, position]))
        row = self.rows[int(np.searchsorted(self.cdf, rng.random(), side="right"))]
        # Keep every valid keyed draw (including its crop and orientation) intact.
        # Supersampled optics can need a larger image than the release minimum.
        if redraw_small and min(row["shape"][:2]) < size:
            if size not in self._eligible:
                rows = [r for r in self.rows if min(r["shape"][:2]) >= size]
                if not rows:
                    raise ValueError("No training photograph can supply requested native patch")
                cdf = np.cumsum([r["sampling_probability"] for r in rows], dtype=np.float64)
                self._eligible[size] = rows, cdf / cdf[-1]
            rows, cdf = self._eligible[size]
            row = rows[int(np.searchsorted(cdf, rng.random(), side="right"))]
        return row, rng

    def patch(self, position, size, *, redraw_small=False):
        row, rng = self.draw(position, size, redraw_small=redraw_small)
        cache = self.root / row["cache"]
        info = cache.stat()
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if self.verified.get(row["id"]) != identity:
            if sha(cache) != row["cache_sha256"]:
                raise ValueError(f"Changed target {row['id']}")
            self.verified[row["id"]] = identity
        image = np.load(cache, mmap_mode="r", allow_pickle=False)
        if (
            image.dtype != np.uint16
            or list(image.shape) != row["shape"]
            or min(image.shape[:2]) < size
        ):
            raise ValueError("Target cannot supply requested native patch")
        y, x = [int(rng.integers(d - size + 1)) for d in image.shape[:2]]
        patch = np.rot90(image[y : y + size, x : x + size], int(rng.integers(4)))
        if rng.integers(2):
            patch = patch[::-1]
        return row["id"], np.ascontiguousarray(patch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--position", type=int, default=0)
    ap.add_argument("--size", type=int, default=320)
    args = ap.parse_args()
    ident, pixels = CorpusPhotos(args.snapshot, args.seed).patch(args.position, args.size)
    print(
        json.dumps(
            {
                "id": ident,
                "shape": list(pixels.shape),
                "patch_sha256": hashlib.sha256(pixels).hexdigest(),
            }
        )
    )
