"""Training exposures for the phase-shared, sensor-frame restorer."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from demosaic.ca_optics import displacement, observe
from demosaic.cfa import pack, unpack
from demosaic.frame_geometry import sensor_frame
from demosaic.unified_gat import signed_gat
from fixed_qualitative import sha
from unified_repeat_training import draw_repeats
from unified_training_data import PROFILES, native
from unified_training_optics import training_lens
from unified_wide_training import draw_wide


class SourceEpoch:
    """Visit every lossless native crop once per shuffled epoch, including the short last shard."""

    def __init__(self, bank):
        self.bank = Path(bank)
        self.index = json.loads((self.bank / "bank.json").read_text())
        self.shards = self.index["shards"]
        self.count = sum(s["count"] for s in self.shards)
        if self.count != self.index["photo_sources"] + self.index["procedural_sources"]:
            raise ValueError("Source and shard counts differ")
        self.epoch = None
        self.verified = set()
        self.cache = OrderedDict()

    def batch(self, start, count, *, device="cuda"):
        groups = []
        while count:
            epoch, offset = divmod(start, self.count)
            if epoch != self.epoch:
                rng = np.random.default_rng(1901533 + epoch)
                self.order = rng.permutation(len(self.shards))
                self.ends = np.cumsum([self.shards[i]["count"] for i in self.order])
                self.epoch = epoch
            segment = int(np.searchsorted(self.ends, offset, side="right"))
            item = self.shards[self.order[segment]]
            pos = offset - (self.ends[segment - 1] if segment else 0)
            take = min(count, item["count"] - pos)
            path = self.bank / item["file"]
            if path not in self.verified:
                if sha(path) != item["sha256"]:
                    raise ValueError(f"Training pixels changed in {path}")
                self.verified.add(path)
            if path not in self.cache:
                self.cache[path] = np.load(path, mmap_mode="r")
                if len(self.cache) > 2:
                    self.cache.popitem(last=False)
            permutation = np.random.default_rng(
                1901533 + epoch * len(self.shards) + segment
            ).permutation(item["count"])
            groups.append(self.cache[path][permutation[pos : pos + take]])
            count -= take
            start += take
        return torch.from_numpy(np.concatenate(groups)).to(device=device, dtype=torch.int32)


NATIVE_CYCLES = (0, 1, 4, 8, 9, 12)


def native_batch(scene, g, rng, *, shared=False):
    n = len(scene)
    size = min(scene.shape[1], 160)
    shot, read = PROFILES[int(rng.integers(len(PROFILES)))]
    warp, field, known, truth = training_lens(
        n, size, g, device=scene.device, return_truth=True, share_optics=shared
    )
    frame = warp.sensor_frame
    if shared:
        known.zero_()
        field.zero_()
    elif rng.random() < 0.72:
        warp = None
        field.zero_()
        truth.zero_()
    raw, colors, wb, target, matrix = native(
        scene,
        size,
        g,
        shot,
        read,
        return_matrix=True,
        lens=warp,
        natural_exposure=True,
        sensor_radiance=True,
    )
    sigma = raw.new_zeros(n, 3)
    return dict(
        raw=raw,
        colors=colors,
        wb=wb,
        target=target,
        matrix=matrix,
        domain="native",
        mask=None,
        field=field,
        available=known,
        truth_field=truth,
        sigma=sigma,
        sensor_frame=frame,
        shared_frame=shared,
        blur_prior=torch.where(torch.rand(n, 1, device=raw.device, generator=g) < 0.4, sigma, -1),
        shot=raw.new_full((n,), shot),
        read=raw.new_full((n,), read),
    )


def night_highlight_batch(scene, g, rng):
    """HDR photo backgrounds, antialiased thin curved material, deep shadow and finite lamps."""
    n, side = len(scene), scene.shape[1]
    size = min(96, ((side - 44) // 2) // 8 * 8)

    def rand(*dims):
        return torch.rand(n, *dims, device=scene.device, generator=g)

    axis = torch.linspace(-1, 1, side, device=scene.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angle = rand(1, 1, 1) * torch.pi
    u = x * angle.cos() + y * angle.sin()
    v = y * angle.cos() - x * angle.sin()
    curve = v - (rand(1, 1, 1) - 0.5) * (u.square() + u) - (rand(1, 1, 1) - 0.5)
    thickness = (1.0 + 3 * rand(1, 1, 1)) / side
    line = (-0.5 * (curve / thickness).square()).exp() * (u.abs() < 0.15 + 0.8 * rand(1, 1, 1))
    scene = scene.permute(0, 3, 1, 2).float() / 65535
    background = scene * 2 ** (-5 + 5 * rand(1, 1, 1)) * (0.7 + 0.6 * rand(3, 1, 1))
    radiance = background + line * (0.0005 + 0.03 * rand(1, 1, 1)) * (0.5 + rand(3, 1, 1))
    for _ in range(3):
        dx, dy = x - (rand(1, 1, 1) * 1.8 - 0.9), y - (rand(1, 1, 1) * 1.8 - 0.9)
        lamp = (
            -0.5
            * (
                (dx / (0.01 + 0.14 * rand(1, 1, 1))).square()
                + (dy / (0.01 + 0.09 * rand(1, 1, 1))).square()
            )
        ).exp()
        radiance += lamp * (0.15 + 0.85 * rand(3, 1, 1)) * rand(1, 1, 1)
    canvas = (radiance.clamp(0, 1) * 65535).round().permute(0, 2, 3, 1)
    meta = {}
    shot, read = PROFILES[int(rng.integers(1, len(PROFILES)))]
    raw, field, colors, wb, a, b, truth = observe(
        canvas,
        g,
        size,
        metadata=meta,
        target_sigma_subtract=0.45,
        target_headroom=True,
        exposure_stops=(-0.5, 4.5),
        noise_profile=(shot, read),
        complex_lens=bool(rng.integers(2)),
    )
    frame = sensor_frame(meta["origin_xy"], meta["sensor_hw"], device=scene.device)
    sy, sx = torch.meshgrid(
        torch.arange(size, device=scene.device),
        torch.arange(size, device=scene.device),
        indexing="ij",
    )
    center = meta["sensor_hw"].flip(1) / 2
    delta = (meta["origin_xy"] - center)[:, :, None, None]
    dx, dy = displacement(
        sx + delta[:, :1],
        sy + delta[:, 1:],
        center.norm(dim=1)[:, None, None, None],
        meta["coefficients"],
    )
    correct = torch.stack((dx[:, 0], dy[:, 0], dx[:, 1], dy[:, 1]), 1)
    known = (rand(1, 1, 1) < 0.55).float()
    sigma = (meta["sensor_sigma"].square() - meta["target_sigma"].square()).clamp_min(0).sqrt()
    return dict(
        raw=pack(raw[:, None]),
        colors=colors,
        wb=wb,
        target=truth,
        matrix=meta["camera_inverse"].inverse(),
        domain="optical",
        mask=None,
        field=field * known,
        available=known,
        truth_field=correct,
        sensor_frame=frame,
        sigma=sigma,
        blur_prior=torch.where(rand(1) < 0.45, sigma, -1),
        shot=a,
        read=b,
        white_cutoff=(1 - 0.5 / (meta["adc_levels"] * (1 - meta["black"]))).reshape(n, 1, 1, 1),
    )


def draw_frame_batch(pool, epoch, step, batch, rng, g):
    cycle = step % 16
    if cycle in NATIVE_CYCLES:
        start = (step // 16 * len(NATIVE_CYCLES) + NATIVE_CYCLES.index(cycle)) * batch
        scene = epoch.batch(start, batch).rot90(int(rng.integers(4)), (1, 2))
        return native_batch(scene, g, rng), "photo"
    if cycle == 2:
        return native_batch(
            pool.sources.batch(step + 72101, batch, rng), g, rng, shared=True
        ), "shared optics"
    if cycle in (3, 7, 11, 15):
        kind = {3: "materials", 7: "flat", 11: "materials", 15: "native"}[cycle]
        return draw_repeats(pool, step + 90837, batch, rng, g, kind), "repeat " + kind
    if cycle in (5, 6, 14):
        kind = {5: "paired", 6: "optical", 14: "field"}[cycle]
        return pool.batch(step + 127101, batch, seed=728119, material=kind), kind
    if cycle == 10:
        return night_highlight_batch(
            pool.sources.batch(step + 88108, batch, rng), g, rng
        ), "dark scene and lamps"
    return draw_wide(pool, step + 77343, batch, rng, g, "native"), "wide photo"


def calibrate_adc(b, g, *, repeat_material=False, repeated=False, states=1, repeats_per_scene=1):
    """Vary the clipping code of individual Bayer phases, keeping the optical target intact."""
    raw = b["raw"]
    n = len(raw)
    if repeats_per_scene > 1 and (repeated or repeat_material or states != 1 or n % repeats_per_scene):
        raise ValueError("Interleaved ADC groups require complete independent scenes")
    count = n // 4 if repeat_material else n // 2 if repeated else n // (states * repeats_per_scene)
    shape = (count, 1, 1, 1)
    device = raw.device
    levels = 2.0 ** torch.randint(12, 17, shape, device=device, generator=g) - 1
    span = (levels * (1 - 0.07 * torch.rand(shape, device=device, generator=g))).round()
    limits = 1 - 0.25 * torch.rand(count, 4, 1, 1, device=device, generator=g) * (
        torch.rand(shape, device=device, generator=g) < 0.28
    )
    if states > 1:
        span, limits = (torch.cat([t] * states) for t in (span, limits))
    if repeats_per_scene > 1:
        span, limits = (t.repeat_interleave(repeats_per_scene, 0) for t in (span, limits))
    if repeated:
        span, limits = (t.repeat_interleave(2, 0) for t in (span, limits))
    if repeat_material:
        span, limits = (torch.cat((t, t)) for t in (span, limits))
    if "white_cutoff" in b:
        span = (0.5 / (1 - b["white_cutoff"])).round()
    cap = (span * limits).round()
    b["saturation_cutoff"] = (cap - 0.5) / span
    # Preserve the measured quantization and noise of real registered camera pairs.
    if b["mask"] is not None:
        b["saturation_cutoff"] = 1 - 0.5 / 65535
    else:
        b["raw"] = torch.minimum((raw * span).round(), cap) / span
        return span


def highlight_loss(z, b):
    pred = signed_gat(z, b["shot"], b["read"], inverse=True)
    target = b["target"]
    wb = b["wb"][:, :, None, None]
    mask = unpack((b["raw"] >= b["saturation_cutoff"]).float())
    # Include neighboring transitions and partly clipped colors. Completely censored cores
    # carry less hue information, while their total radiance remains lower-bounded.
    area = F.avg_pool2d(mask, 7, 1, 3, count_include_pad=False)
    visible = area * (1.2 - area)
    p = (wb * pred).clamp_min(0).log1p()
    t = (wb * target).clamp_min(0).log1p()
    diff = (p - t)[..., 8:-8, 8:-8]
    weight = visible[..., 8:-8, 8:-8]
    hue = diff[:, (0, 2)] - diff[:, 1:2]
    loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=0.025).mean(
        1, keepdim=True
    )
    loss += 0.45 * F.smooth_l1_loss(hue, torch.zeros_like(hue), reduction="none", beta=0.025).mean(
        1, keepdim=True
    )
    return (loss * weight).sum() / weight.sum().clamp_min(1)
