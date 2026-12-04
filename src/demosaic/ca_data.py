"""Paired sharp RGB and misregistered noisy CFA patches from the admitted Commons corpus."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from .cfa import color_indices, mosaic, unpack
from .data import camera_pair
from .lateral_ca import RadialCA
from .noise import add_noise
from .scene_data import sample_scene_recipe


def radial_observation(image, recipe, profile, origin, sensor_hw, size, border, blur):
    """Apply wavelength-dependent optics before pixel integration, CFA, noise and ADC.

    The supplied 2x camera canvas has a real photographic guard border. Each
    output pixel integrates four subpixel samples at the displaced scene position.
    """
    wb = torch.tensor(recipe.wb, dtype=torch.float32)
    inv = torch.tensor(recipe.camera_inverse, dtype=torch.float32)
    linear = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float() * (
        recipe.exposure / 65535
    )
    clean, target = camera_pair(linear, inv[None], wb[None], reconstruct_highlights=True)
    cut = 2 * border
    gt = torch.nn.functional.avg_pool2d(target[0, :, cut : cut + 2 * size, cut : cut + 2 * size], 2)
    sy, sx = np.mgrid[: 2 * size, : 2 * size].astype(float)
    xx = origin[0] + (sx + 0.5) / 2 - 0.5
    yy = origin[1] + (sy + 0.5) / 2 - 0.5
    planes = []
    for c in range(3):
        dx, dy = profile.offset(xx, yy, sensor_hw, c, inverse=True)
        source = gaussian_filter(clean[0, c].numpy(), sigma=2 * blur[c], mode="nearest")
        samples = map_coordinates(
            source, (sy + cut + 2 * dy, sx + cut + 2 * dx), order=1, mode="nearest"
        )
        planes.append(samples.reshape(size, 2, size, 2).mean((1, 3)))
    colors = color_indices(recipe.pattern)
    noisy = add_noise(
        mosaic(torch.from_numpy(np.stack(planes))[None], colors),
        recipe.shot,
        recipe.read,
        black_level=recipe.black,
        generator=torch.Generator().manual_seed(recipe.noise_seed),
    )
    return unpack(noisy)[0, 0], gt


class CACorpus(torch.utils.data.Dataset):
    """One crop per distinct training source per epoch, deterministic across workers."""

    def __init__(self, manifest, *, size=64, split="train", seed=81273, epoch=0):
        self.manifest = Path(manifest)
        self.rows = []
        with self.manifest.open() as f:
            for line in f:
                r = json.loads(line)
                if r["split"] == split:
                    self.rows.append((r["id"], str(self.manifest.parent / r["cache"])))
        if not self.rows or len({r[0] for r in self.rows}) != len(self.rows):
            raise ValueError("Expected distinct sources in the requested split")
        if size < 16 or size % 2 or epoch < 0:
            raise ValueError("Expected even native size >=16 and nonnegative epoch")
        self.size, self.seed, self.epoch = size, seed, epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        identifier, path = self.rows[i]
        seed = int.from_bytes(
            hashlib.sha256(f"{self.seed}/{self.epoch}/{identifier}".encode()).digest()[:8], "little"
        )
        rng = np.random.default_rng(seed)
        recipe = sample_scene_recipe(seed)
        h, w = map(int, rng.choice([(4000, 6000), (6336, 9504), (8746, 11662)]))
        ox = int(rng.integers(0, (w - self.size) // 2 + 1)) * 2
        oy = int(rng.integers(0, (h - self.size) // 2 + 1)) * 2
        knots = (0.0, 0.35, 0.7, 1.0)
        # Independent linear and cubic radial displacement, up to several pixels
        # at the corner. Include exact zero CA, under-correction and imperfect profiles.
        amplitudes = rng.uniform(-3.5, 3.5, (2, 1))
        cubic = rng.uniform(-1.75, 1.75, (2, 1))
        true = (amplitudes + cubic * np.square(knots)) / (np.hypot(h, w) / 2)
        nominal = true * rng.uniform(0.65, 1.2, (2, 1))
        if rng.random() < 0.15:
            true[:] = 0
            nominal[:] = 0
        actual = RadialCA(knots, *map(tuple, true))
        nominal = RadialCA(knots, *map(tuple, nominal))
        sigma = rng.uniform(0.35, 1.25) if rng.random() < 0.85 else 0.0
        blur = tuple(sigma * rng.uniform(0.8, 1.2, 3))
        border = 13  # max 5.25 px shift and Gaussian optical support
        side = 2 * (self.size + 2 * border)
        source = np.load(path, mmap_mode="r")
        y = int(rng.integers(0, source.shape[0] - side + 1))
        x = int(rng.integers(0, source.shape[1] - side + 1))
        raw, gt = radial_observation(
            source[y : y + side, x : x + side],
            recipe,
            actual,
            (ox, oy),
            (h, w),
            self.size,
            border,
            blur,
        )
        return {
            "raw": raw,
            "target": gt,
            "source_id": identifier,
            "source_xywh": [x, y, side, side],
            "sensor_hw": [h, w],
            "origin_xy": [ox, oy],
            "profile": vars(nominal),
            "true_profile": vars(actual),
            "blur_sigma": blur,
            "camera": vars(recipe),
        }


def conditioning_maps(profile, origin, shape, size):
    """Four red/blue lookup displacements in native pixels, in x/y channel order."""
    yy, xx = np.mgrid[:size, :size]
    return np.stack(
        [v for c in (0, 2) for v in profile.offset(xx + origin[0], yy + origin[1], shape, c)]
    ).astype("f")
