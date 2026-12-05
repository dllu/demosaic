"""Pack a native, lossless 96-pixel training crop from every admitted source for Colab."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from prepare_ca_scenes import digest, write_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--side", type=int, default=96)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    source = args.source / "bank.json"
    bank = json.loads(source.read_text())
    if bank["photo_sources"] != 90778 or bank["procedural_sources"] != 18156:
        raise ValueError("Expected the complete training corpus")
    if args.side < 64 or args.side > bank["side"]:
        raise ValueError("Invalid native training crop size")
    args.destination.mkdir(parents=True, exist_ok=True)

    def crop(item):
        source_path = args.source / item["file"]
        if digest(source_path) != item["sha256"]:
            raise ValueError(f"Source shard changed at {source_path}")
        images = np.load(source_path, mmap_mode="r")
        seed = int(item["sha256"][:16], 16)
        rng = np.random.default_rng(seed)
        xy = rng.integers(0, images.shape[1] - args.side + 1, (len(images), 2))
        target = args.destination / item["file"]
        with tempfile.NamedTemporaryFile(dir=args.destination, delete=False) as f:
            np.save(
                f,
                np.stack(
                    [im[y : y + args.side, x : x + args.side] for (x, y), im in zip(xy, images)]
                ),
            )
            tmp = f.name
        os.replace(tmp, target)
        return {**item, "sha256": digest(target), "parent_shard_sha256": item["sha256"]}

    with ThreadPoolExecutor(args.workers) as pool:
        shards = list(pool.map(crop, bank["shards"]))
    receipt = {
        **bank,
        "side": args.side,
        "parent_bank_sha256": digest(source),
        "crop_source_sha256": digest(__file__),
        "shards": shards,
    }
    write_receipt(args.destination / "bank.json", receipt)


if __name__ == "__main__":
    main()
