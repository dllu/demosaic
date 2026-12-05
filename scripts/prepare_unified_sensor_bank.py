"""Prepare lossless measured and native camera patches for remote unified training."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from demosaic.paired_training import PairedDataset
from demosaic.raw_clean import RawCleanDataset
from fixed_qualitative import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()
    torch.set_num_threads(2)
    recipe = json.loads(
        Path("docs/results/full-corpus-training-setup-v1/publication.json").read_text()
    )
    paired_path = Path(recipe["archives"][2]["original"]["path"])
    if sha(paired_path) != recipe["archives"][2]["original"]["sha256"]:
        raise ValueError("Unexpected measured training manifest")
    raw_path = Path("/mnt/external/demosaic/raw-clean-public-extension-v2/bin4/manifest.json")
    for name in ("paired", "native"):
        seed = 190753
        data = (
            PairedDataset(paired_path, patch_size=a.size, seed=seed)
            if name == "paired"
            else RawCleanDataset(
                raw_path,
                patch_size=a.size,
                seed=seed,
                augmentation_downsample=2,
                optical_blur_probability=0.0,
            )
        )
        out = a.output / name
        out.mkdir(parents=True, exist_ok=True)
        binding = dict(
            manifest=data.sha256, size=a.size, seed=seed, count=a.count, sources=sorted(data.scenes)
        )
        shards = []
        for start in range(0, a.count, 32):
            samples = [data[i] for i in range(start, min(start + 32, a.count))]
            keys = (
                (
                    "packed",
                    "colors",
                    "wb",
                    "matrix",
                    "sensor_reference",
                    "sensor_mask",
                    "shot",
                    "read",
                    "target",
                )
                if name == "paired"
                else ("camera_rgb", "matrix", "wb")
            )
            arrays = {key: np.stack([s[key].numpy() for s in samples]) for key in keys}
            if name == "paired":
                # Coarse AHD contributes color only. Preserve the independent measured channels losslessly.
                arrays["coarse"] = torch.nn.functional.avg_pool2d(
                    torch.from_numpy(arrays.pop("target")), 4
                ).numpy()
            path = out / f"{start:05d}.npz"
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, **arrays)
            os.replace(path.with_suffix(".tmp"), path)
            shards.append(dict(file=path.name, count=len(samples), sha256=sha(path)))
        (out / "index.json").write_text(json.dumps(dict(**binding, shards=shards), indent=2) + "\n")
        print(name, len(shards), flush=True)


if __name__ == "__main__":
    main()
