"""Data and identity checks for the two post-80k NAFNet stages."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from backbone_training_data import SEED, StageOne
from benchmark_sensor_backbones import digest
from corpus_v2_queue import SCENES
from corpus_v2_sampling import CorpusPhotos
from naf_sensor_training import TrainingBank
from paired_optical_training import optical_pair
from pixelshift_training import PixelShiftBank
from safetensors import safe_open
from unified_frame_training import calibrate_adc
from unified_training_data import PROFILES

from demosaic.cfa import PATTERNS, color_indices, mosaic

CONFIG = Path("configs/nafnet-continuation.json")


def read(path):
    return json.loads(path.read_text())


def parent_endpoint(directory, expected_step, expected_recipe=None):
    ck = directory / f"{directory.name}-{expected_step:06d}.safetensors"
    receipt = read(ck.with_suffix(".json"))
    recipe = read(directory / "recipe.json")
    recipe_sha = digest(directory / "recipe.json")
    sha = digest(ck)
    with safe_open(ck, framework="pt") as f:
        meta = f.metadata()
    if not (
        receipt["complete"] is True
        and recipe["run_name"] == directory.name
        and receipt["step"] == recipe["steps"] == expected_step
        and receipt["checkpoint"] == ck.name
        and receipt["sha256"] == sha
        and receipt["recipe"] == meta["recipe"] == recipe_sha
        and (expected_recipe is None or expected_recipe == recipe_sha)
        and receipt["examples"] == expected_step * recipe["batch"]
        and meta["architecture"] == "NativeSensorBackbone"
        and meta["backbone"] == "nafnet"
        and meta["weights"] == "EMA"
        and int(meta["step"]) == expected_step
    ):
        raise ValueError(f"Inconsistent completed parent: {ck}")
    return ck, sha, recipe, meta


def frozen_photos(root, release, seed):
    directory = root / release
    completion = read(root / "completion.json")
    receipt = read(directory / "receipt.json")
    if (
        receipt["final"] is not True
        or receipt["snapshot"] != release
        or digest(directory / "receipt.json") != completion["snapshot_receipt_sha256"]
    ):
        raise ValueError("Expected the completed, source-bound corpus release")
    for name, expected in receipt["files"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed corpus release file: {name}")
    holes = root / "holdouts.json"
    if digest(holes) != json.loads(receipt["settings"]["prepare"])["holdouts"]:
        raise ValueError("Corpus holdout roster differs")
    excluded = {r["id"] for r in read(holes)["photos"]}
    sampler = CorpusPhotos(directory, seed=completion["seed"])
    if any(r["id"] in excluded or SCENES.search(r["title"]) for r in sampler.rows):
        raise ValueError("A protected capture or held-out photo is in the training split")
    if not completion["verified_draws"]:
        raise ValueError("Missing corpus sampler replay")
    for row in completion["verified_draws"]:
        key, patch = sampler.patch(row["position"], completion["patch_size"])
        if key != row["id"] or hashlib.sha256(patch).hexdigest() != row["patch_sha256"]:
            raise ValueError("Published corpus sample did not replay")
    sampler.seed = seed
    return sampler, {
        "snapshot": str(directory),
        "completion_sha256": digest(root / "completion.json"),
        "receipt_sha256": completion["snapshot_receipt_sha256"],
        "manifest_sha256": sampler.manifest_sha256,
        "holdouts_sha256": digest(holes),
        "attribution_sha256": receipt["files"]["attribution.csv"],
        "photos": len(sampler.rows),
    }


class ContinuationBatches(StageOne):
    def __init__(self, photos, parent_sources, tails=None):
        self.tails = tails
        self.sampler = photos
        root = Path(".cache/unified-v10/data")
        self.paired = TrainingBank(root / "paired")
        self.native = TrainingBank(root / "native")
        self.pixelshift = PixelShiftBank(root / "pixelshift/train")
        banks = {k: getattr(self, k).index_sha for k in ("paired", "native", "pixelshift")}
        if any(parent_sources[k] != v for k, v in banks.items()):
            raise ValueError("A measured training bank differs from the parent")
        self.sources = {**banks, "photo": photos.manifest_sha256}
        self.patterns = torch.stack([color_indices(k, device="cuda") for k in PATTERNS])

    def photos(self, first, count, size, rng, *, redraw_small=False):
        # The release sampler keys source, crop and orientation by seed and position.
        patches = [
            self.sampler.patch(i, size, redraw_small=redraw_small)[1]
            for i in range(first, first + count)
        ]
        return torch.from_numpy(np.stack(patches)).cuda().int()

    def batch(self, step, offset, n, size, effective):
        batch = super().batch(step, offset, n, size, effective)
        if self.tails is None or batch["domain"] not in ("photo", "native", "flat"):
            return batch
        shot = batch["shot"][:, None, None, None]
        read_noise = batch["read"][:, None, None, None]
        if not torch.any(shot > 0):
            return batch
        # Reacquire the same latent photo. Inject the measured tail in sensor units
        # before ADC clipping/quantization; retain the real cameras' original codes.
        g = torch.Generator(device=shot.device).manual_seed((SEED + step * 8192 + offset) ^ 0xBA7E)
        mean = mosaic(batch["target"], batch["colors"]).clamp_min(0)
        baseline = torch.poisson(mean / shot, generator=g) * shot
        raw = (
            baseline + torch.randn(mean.shape, device=mean.device, generator=g) * read_noise.sqrt()
        )
        batch["raw"] = raw.clamp_min(-0.025)
        self.tails.apply(batch, g, negative_only=True)
        calibrate_adc(batch, g)
        return batch

    def optics(self, step, offset, count, size, effective):
        first = ((step - 1) * effective + offset) // 2
        n = count // 2
        photo = self.photos(first, n, 2 * size, None)
        seed = self.sampler.seed + step * 8192 + offset
        g = torch.Generator(device=photo.device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        shot, read_noise = PROFILES[int(rng.integers(len(PROFILES)))]
        pupil = "circular" if rng.random() < 0.5 else None
        batch = optical_pair(
            photo,
            size,
            g,
            shot,
            read_noise,
            shaded=rng.random() < 0.25,
            shared_psf=True,
            pupil_model=pupil,
        )
        if self.tails is not None:
            self.tails.apply(batch, g, negative_only=True)
        calibrate_adc(batch, g, states=2)
        batch["domain"] = "circular-pupil" if pupil else "gaussian-psf"
        return batch


def schedule(config, step):
    if not 1 <= step <= config["steps"]:
        raise ValueError("Step outside the new optimizer schedule")
    size = next(size for through, size in config["patch_schedule"] if step <= through)
    peak, floor = config["lr_peak"], config["lr_floor"]
    lr = peak * min(1.0, step / config["warmup"])
    if step > config["decay_start"]:
        phase = (step - config["decay_start"]) / (config["steps"] - config["decay_start"])
        lr = floor + (peak - floor) * (1 + math.cos(math.pi * phase)) / 2
    return size, lr
