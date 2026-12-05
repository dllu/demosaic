"""Cache measured training patches from the admitted RAW-pair split for mixed batches."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from fixed_qualitative import sha

from demosaic.paired_training import PairedDataset


def prepare(manifest, out, count, size, seed):
    dataset = PairedDataset(manifest, patch_size=size, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "manifest_sha256": sha(manifest),
        "seed": seed,
        "count": count,
        "size": size,
        "sources": sorted(dataset.scenes),
    }
    keys = ("packed", "colors", "wb", "shot", "read", "sensor_reference", "sensor_mask")
    arrays = {}
    for i in range(count):
        sample = dataset[i]
        for k in keys:
            value = sample[k].numpy()
            if i == 0:
                arrays[k] = np.lib.format.open_memmap(
                    out / (k + ".tmp.npy"),
                    mode="w+",
                    dtype=value.dtype,
                    shape=(count, *value.shape),
                )
            arrays[k][i] = value
    for k in keys:
        arrays[k].flush()
        os.replace(out / (k + ".tmp.npy"), out / (k + ".npy"))
    meta["files"] = {k: sha(out / (k + ".npy")) for k in keys}
    (out / "index.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=683971)
    a = parser.parse_args()
    prepare(a.manifest, a.output, a.count, a.size, a.seed)
