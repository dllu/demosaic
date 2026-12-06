"""Stratified measured, native-camera and optical training inputs for the sensor NAF model."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.color import render
from demosaic.unified_gat import signed_gat
from fixed_qualitative import sha
from unified_factorial_training import factorial_materials
from unified_frame_training import night_highlight_batch
from unified_training_data import PROFILES, native
from unified_training_optics import training_lens


class TrainingBank:
    def __init__(self, path, index="index.json"):
        self.path = Path(path)
        self.index_sha = sha(self.path / index)
        self.entries = json.loads((self.path / index).read_text())["shards"]
        self.cache = OrderedDict()
        self.verified = set()

    def batch(self, i, batch, rng):
        # A shuffled shard epoch gives every training source shard equal exposure.
        epoch, offset = divmod(i // 32, len(self.entries))
        order = np.random.default_rng(34127 + epoch).permutation(len(self.entries))
        row = self.entries[order[offset]]
        name = row["file"]
        if name not in self.cache:
            path = self.path / name
            if name not in self.verified:
                if sha(path) != row["sha256"]:
                    raise ValueError(f"Training shard changed: {path}")
                self.verified.add(name)
            if path.suffix == ".npz":
                with np.load(path) as f:
                    arrays = {k: f[k] for k in f.files}
            else:
                arrays = {"photo": np.load(path, mmap_mode="r")}
            self.cache[name] = arrays
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        arrays = self.cache[name]
        ix = rng.choice(row["count"], batch, replace=batch > row["count"])
        return {k: torch.from_numpy(v[ix]).cuda() for k, v in arrays.items()}


def native_labels(raw, colors, target, wb, matrix, shot, read, kind):
    n, _, h, w = raw.shape
    zero = raw.new_zeros(n, 4, 2 * h, 2 * w)
    return dict(
        raw=raw,
        colors=colors,
        target=target,
        wb=wb,
        matrix=matrix,
        shot=shot.reshape(n),
        read=read.reshape(n),
        field=zero,
        truth_field=zero,
        available=raw.new_zeros(n, 1, 1, 1),
        sigma=raw.new_zeros(n, 3),
        blur_prior=raw.new_full((n, 3), -1),
        mask=None,
        domain=kind,
    )


SCHEDULE = (
    "paired",
    "photo",
    "camera",
    "optical",
    "factorial",
    "paired",
    "photo",
    "camera",
    "flat",
    "photo",
    "paired",
    "optical",
    "camera",
    "photo",
    "factorial",
    "paired",
    "flat",
    "camera",
    "photo",
    "lamp",
)


# Midpoints in log gain divide the measured operating range into contiguous strata.
_LOG_SHOT = np.log([shot for shot, _ in PROFILES[1:]])
_LOG_SHOT_EDGES = np.r_[
    _LOG_SHOT[0] - 0.5 * (_LOG_SHOT[1] - _LOG_SHOT[0]),
    0.5 * (_LOG_SHOT[:-1] + _LOG_SHOT[1:]),
    _LOG_SHOT[-1] + 0.5 * (_LOG_SHOT[-1] - _LOG_SHOT[-2]),
]


def continuous_sensor_profile(index, seed, *, wide_read=False):
    """Sample gain within its log stratum and independent input-referred read noise."""
    # The zero-noise draws and one third of ordinary noisy draws retain the
    # original calibration. Keep the scene and geometry RNG streams independent.
    rng = np.random.default_rng(seed ^ 0x47774B)
    if index == 0 or rng.random() < 1 / 3:
        return PROFILES[index]
    lo, hi = _LOG_SHOT_EDGES[index - 1 : index + 1]
    shot = float(np.exp(rng.uniform(lo, hi)))
    read_e = np.exp(rng.uniform(np.log(0.5), np.log(12.0))) if wide_read else rng.uniform(0.7, 5.0)
    return shot, float((shot * read_e) ** 2)


def draw(
    banks,
    i,
    n,
    size,
    gen,
    rng,
    *,
    separate_colors=False,
    paired_optics=False,
    independent_occlusions=False,
    shaded_optics=False,
    shared_psf=False,
    circular_pupil=False,
    crossed_cfa=False,
    continuous_noise=False,
    wide_read=False,
    phase_exposures=False,
    woven_materials=False,
):
    kind = SCHEDULE[i % len(SCHEDULE)]
    # Condense to this domain's sequence so every domain actually traverses its shards.
    j = i // len(SCHEDULE) * SCHEDULE.count(kind) + SCHEDULE[: i % len(SCHEDULE)].count(kind)
    if kind == "paired":
        p = banks["paired"].batch(j, n, rng)
        b = native_labels(
            p["packed"],
            p["colors"],
            p["sensor_reference"],
            p["wb"],
            p["matrix"],
            p["shot"],
            p["read"],
            kind,
        )
        b.update(mask=p["sensor_mask"], coarse=p["coarse"])
        return b
    profile = int(rng.integers(len(PROFILES)))
    shot, read = (
        continuous_sensor_profile(profile, gen.initial_seed(), wide_read=wide_read)
        if continuous_noise and kind in ("photo", "camera", "flat")
        else PROFILES[profile]
    )
    if crossed_cfa:
        from cfa_repeat_training import crossed_optical_batch

        photos = banks["photo"].batch(i, n // 8, rng)["photo"].int()
        photos = photos.rot90(int(rng.integers(4)), (1, 2))
        pupil = None
        if kind == "optical":
            pupil = "circular" if j % 3 else "matched-gaussian"
        return crossed_optical_batch(photos, size, gen, shot, read, pupil=pupil)
    if kind == "camera":
        p = banks["native"].batch(j, n, rng)
        scene = p["camera_rgb"] * torch.exp2(
            torch.empty(n, 1, 1, 1, device="cuda").uniform_(-2.8, 1.5, generator=gen)
        )
        colors = torch.stack([color_indices(k, device="cuda") for k in PATTERNS])[
            torch.randint(4, (n,), device="cuda", generator=gen)
        ]
        signal = mosaic(scene, colors).clamp_min(0)
        obs = torch.poisson(signal / shot, generator=gen) * shot if shot > 0 else signal
        obs = obs + torch.randn(obs.shape, device="cuda", generator=gen) * read**0.5
        return native_labels(
            obs.clamp(-0.03, 1),
            colors,
            scene,
            p["wb"],
            p["matrix"],
            obs.new_full((n,), shot),
            obs.new_full((n,), read),
            "native",
        )
    if kind == "optical" and paired_optics:
        from paired_optical_training import optical_pair

        photo = banks["photo"].batch(i, n // 2, rng)["photo"].int()
        photo = photo.rot90(int(rng.integers(4)), (1, 2))
        shared = shared_psf and j % 2 == 0
        pupil_model = None
        if circular_pupil and shared:
            pupil_model = "matched-gaussian" if (j // 2) % 3 == 1 else "circular"
        return optical_pair(
            photo,
            size,
            gen,
            shot,
            read,
            shaded=shaded_optics and j % 3 == 1,
            shared_psf=shared,
            pupil_model=pupil_model,
        )
    if (
        kind == "factorial"
        and "surfaces" in banks
        and i % len(SCHEDULE) == SCHEDULE.index("factorial")
    ):
        from photographic_material_training import photographic_materials

        # Visit a different shuffled shard at each wide-field material slot.
        scenes = banks["surfaces"].batch(32 * (i // len(SCHEDULE)), n // 2, rng)["photo"]
        scenes = scenes.rot90(int(rng.integers(4)), (1, 2))
        material_noise = PROFILES[int(rng.integers(3, 8))]
        if phase_exposures:
            from phase_exposure_training import translated_exposures

            return translated_exposures(scenes[: n // 4], size, gen, material_noise)
        return photographic_materials(scenes, size, gen, material_noise)
    photo = banks["photo"].batch(i, n // 4 if kind == "factorial" else n, rng)["photo"].int()
    photo = photo.rot90(int(rng.integers(4)), (1, 2))
    if kind == "factorial":
        if woven_materials and j % 4 in (1, 2):
            from woven_material_training import woven_materials as render_wires

            return render_wires(photo, size, gen, PROFILES[int(rng.integers(3, 8))])
        return factorial_materials(
            photo,
            size,
            gen,
            PROFILES[int(rng.integers(3, 8))],
            separate_colors=separate_colors,
            independent_occlusions=independent_occlusions,
        )
    if kind == "lamp":
        return night_highlight_batch(photo, gen, rng)
    warp, field, known, truth = training_lens(n, size, gen, device=photo.device, return_truth=True)
    frame = warp.sensor_frame
    sigma = field.new_zeros(n, 3)
    if kind != "optical":
        warp = None
        field.zero_()
        truth.zero_()
    else:
        from demosaic.ca_optics import optical_blur

        sigma = torch.rand(n, 3, device="cuda", generator=gen) * 1.4
        geometric_warp = warp

        def warp(image):
            # training_lens uses twice-native coordinates inside its sampling operator.
            return geometric_warp(optical_blur(image, sigma / 2))

    raw, c, wb, gt, matrix = native(
        photo,
        size,
        gen,
        shot,
        read,
        flat=kind == "flat",
        return_matrix=True,
        lens=warp,
        natural_exposure=True,
        sensor_radiance=True,
    )
    b = native_labels(
        raw, c, gt, wb, matrix, raw.new_full((n,), shot), raw.new_full((n,), read), kind
    )
    b.update(
        field=field,
        truth_field=truth,
        available=known,
        sensor_frame=frame,
        sigma=sigma,
        blur_prior=torch.where(torch.rand(n, 1, device="cuda", generator=gen) < 0.4, sigma, -1),
    )
    return b


def measured_loss(z, b):
    pred = signed_gat(z, b["shot"], b["read"], inverse=True)
    valid = b["mask"].bool()
    err = (pred - b["target"]).square()
    mask = valid[..., 8:-8, 8:-8]
    mse = (err[..., 8:-8, 8:-8] * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)
    good = F.avg_pool2d(valid.any(1, keepdim=True).float(), 4) >= 0.999
    coarse = render(F.avg_pool2d(pred, 4), b["wb"], b["matrix"])
    target = render(b["coarse"], b["wb"], b["matrix"])
    error = (coarse - target).square() * good
    display = error[..., 2:-2, 2:-2].sum((1, 2, 3)) / (
        3 * good[..., 2:-2, 2:-2].sum((1, 2, 3))
    ).clamp_min(1)
    return torch.log1p(mse / 1e-6).mean() + 0.45 * torch.log1p(display / 0.0035**2).mean()


def flat_chroma(z, b):
    linear = signed_gat(z, b["shot"], b["read"], inverse=True)
    err = (linear - b["target"]) * b["wb"][:, :, None, None]
    opponent = err[:, (0, 2)] - err[:, 1:2]

    # Separable Gaussian bands, truncated at 3 sigma, with valid interiors where available.
    def smooth(t, s):
        r = 3 * s
        axis = torch.arange(-r, r + 1, device=t.device)
        g = (-0.5 * (axis / s).square()).softmax(0)
        x = F.conv2d(
            F.pad(t, (r, r, 0, 0), mode="replicate"),
            g.view(1, 1, 1, -1).expand(2, -1, -1, -1),
            groups=2,
        )
        return F.conv2d(
            F.pad(x, (0, 0, r, r), mode="replicate"),
            g.view(1, 1, -1, 1).expand(2, -1, -1, -1),
            groups=2,
        )

    a, b16, c = (smooth(opponent, s) for s in (4, 16, 48))
    unit = (
        4 / 65535
        + 0.006 * (b["shot"] * b["target"].clamp_min(0).mean((1, 2, 3)) + b["read"]).sqrt()
    )
    return (
        sum(
            torch.log1p((v[..., 16:-16, 16:-16].square().mean((1, 2, 3))) / unit.square()).mean()
            for v in (a - b16, b16 - c)
        )
        / 2
    )
