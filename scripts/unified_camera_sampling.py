"""Draw fresh measured and native patches from the admitted source arrays for each update."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from demosaic.paired_training import PairedDataset
from demosaic.raw_clean import RawCleanDataset
from fixed_qualitative import sha


class CameraSourceBank:
    def __init__(self, dataset, *, paired):
        self.dataset = dataset
        self.paired = paired
        self.index_sha = dataset.sha256

    def batch(self, i, batch, rng):
        # The training step's fresh RNG state determines scene, crop, orientation
        # and exposure on every draw, including exact retries of an update.
        samples = [self.dataset[int(index)] for index in rng.integers(2**48, size=batch)]
        keys = (
            ("packed", "colors", "wb", "matrix", "sensor_reference", "sensor_mask", "shot", "read")
            if self.paired
            else ("camera_rgb", "matrix", "wb")
        )
        result = {key: torch.stack([s[key] for s in samples]).cuda() for key in keys}
        if self.paired:
            reference = torch.stack([s["target"] for s in samples])
            result["coarse"] = F.avg_pool2d(reference, 4).cuda()
        return result


def camera_sources(directory, size):
    directory = Path(directory)
    binding = json.loads((directory / "binding.json").read_text())
    if size != binding["sample_size"]:
        raise ValueError("Camera sampling recipe and requested training patch size differ")
    cache = directory / "arrays"
    options = dict(
        patch_size=size, seed=binding["seed"], content_cache=cache if cache.is_dir() else None
    )
    paired = PairedDataset(
        directory / "paired.json", camera_sampling_weights=binding["camera_weights"], **options
    )
    native = RawCleanDataset(
        directory / "native.json",
        augmentation_downsample=2,
        optical_blur_probability=0.0,
        **options,
    )
    if (paired.sha256, native.sha256) != (binding["paired_manifest"], binding["native_manifest"]):
        raise ValueError("Camera sampling requires the original reviewed manifests")
    if (len(paired.scenes), len(native.scenes)) != (
        binding["paired_groups"],
        binding["native_groups"],
    ):
        raise ValueError("Camera scene inventory differs from the source binding")
    return (
        {
            "paired": CameraSourceBank(paired, paired=True),
            "native": CameraSourceBank(native, paired=False),
        },
        dict(**binding, recipe_sha256=sha(directory / "binding.json")),
    )
