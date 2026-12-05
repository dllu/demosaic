"""Select intact training shards for a bandwidth-limited end-to-end Colab phase."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from prepare_ca_scenes import digest, write_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/unified-gat-v1"))
    parser.add_argument("--small", type=Path, default=Path(".cache/ca-direct-v1/bank0"))
    args = parser.parse_args()
    seed = 472591
    rng = np.random.default_rng(seed)
    for bank, count in [(args.small, 32), (args.root / "bank2", 12)]:
        parent = bank / "bank.json"
        source = json.loads(parent.read_text())
        dst = args.root / ("compact-" + bank.name)
        dst.mkdir(exist_ok=True, parents=True)
        # Exclude the partial last shard. Both hosts consume the same selection and bytes.
        indices = rng.choice(len(source["shards"]) - 1, count, replace=False)
        items = [source["shards"][index] for index in indices]
        photos = 0
        procedural = 0
        for item in items:
            src = bank / item["file"]
            if digest(src) != item["sha256"]:
                raise ValueError(f"Training shard hash mismatch at {src}")
            output = dst / src.name
            if not output.exists():
                try:
                    output.hardlink_to(src)
                except OSError:
                    shutil.copyfile(src, output)
            if digest(output) != item["sha256"]:
                raise ValueError(f"Staged shard differs at {output}")
            start = int(src.stem)
            # prepare_ca_scenes inserts one procedural example after each fifth photo,
            # starting immediately after the first, independently of shard boundaries.
            n = sum(k % 6 == 1 for k in range(start, start + item["count"]))
            procedural += n
            photos += item["count"] - n
        record = {
            **source,
            "photo_sources": photos,
            "procedural_sources": procedural,
            "parent_bank_sha256": digest(parent),
            "shards": items,
            "subset_seed": seed,
            "parent_index": str(parent),
        }
        write_receipt(dst / "bank.json", record)


if __name__ == "__main__":
    main()
