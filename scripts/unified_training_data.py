"""Physical Bayer observations and signed-GAT targets for unified restoration training."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from spectral_interventions import intervention
from train_spectral_ca import PROFILES
from train_supported_ca import wire_batch
from unified_training_optics import training_lens

from demosaic.ca_optics import observe
from demosaic.cfa import PATTERNS, color_indices, mosaic, pack
from demosaic.color import linear_to_srgb
from demosaic.data import camera_pair
from demosaic.unified_gat import signed_gat

SEED = 730319


def teacher_batch(directory, entry):
    path = directory / entry["path"]
    if sha(path) != entry["sha256"]:
        raise ValueError("Changed teaching observation")
    with np.load(path) as f:
        out = {k: torch.from_numpy(f[k]).cuda() for k in f.files}
    return {**out, "mask": None, "domain": entry["domain"]}


def predict(model, b):
    model.set_noise(b["shot"], b["read"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(
            b["raw"],
            None,
            b["colors"],
            b["wb"],
            b["matrix"],
            lens_offsets=b["field"],
            prior_present=b["available"],
            blur_sigma=b["blur_prior"],
            normalization_scale=b.get("normalization_scale"),
            return_gat=True,
            return_aux=True,
        )


def native(
    scene,
    size,
    g,
    shot,
    read,
    flat=False,
    repeats=1,
    return_matrix=False,
    lens=None,
    natural_exposure=False,
    sensor_radiance=False,
    exposure_range=(-3.5, 2.5),
    natural_fraction=0.55,
    quantize=True,
):
    b = len(scene)

    def draw(*dims):
        return torch.rand(b, *dims, device=scene.device, generator=g)

    rgb = scene[:, :size, :size].permute(0, 3, 1, 2).float() / 65535
    if flat:
        axis = torch.linspace(-0.5, 0.5, size, device=scene.device)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        slope = 1 + (draw(1, 1, 1) - 0.5) * xx + (draw(1, 1, 1) - 0.5) * yy
        rgb = (
            2 ** (-10 + 11 * draw(1, 1, 1))
            * (0.4 + draw(3, 1, 1))
            * torch.where(draw(1, 1, 1) < 0.5, 1, slope)
        )
    # Vary WB and primaries independently of Bayer phase and brightness.
    w = 2 ** (-0.55 + 2.45 * draw(3))
    w[:, 1] = 1
    inv = draw(3, 3) * (0.1 + 0.2 * draw(1, 1))
    inv = inv + torch.diag_embed(1 - inv.sum(2))
    low, high = exposure_range
    exposure = 2 ** (low + (high - low) * draw(1, 1, 1))
    if natural_exposure:
        exposure = torch.where(draw(1, 1, 1) < natural_fraction, 1.0, exposure)
    clean, gt = camera_pair(rgb * exposure, inv, w, reconstruct_highlights=True)
    c = torch.stack([color_indices(p, device=scene.device) for p in PATTERNS])[
        torch.randint(4, (b,), device=scene.device, generator=g)
    ]
    if sensor_radiance:
        gt = clean
    sites = mosaic(clean if lens is None else lens(clean), c).clamp_min(0)
    if repeats > 1:
        sites, c, w, gt = (v.repeat_interleave(repeats, dim=0) for v in (sites, c, w, gt))
    raw = torch.poisson(sites / shot, generator=g) * shot if shot > 0 else sites
    raw = raw + torch.randn(raw.shape, device=scene.device, generator=g) * math.sqrt(read)
    if quantize:
        raw = (raw.clamp(-0.025, 1) * 65535).round() / 65535
    batch = (raw, c, w, gt)
    if return_matrix:
        return (*batch, torch.linalg.inv(inv).repeat_interleave(repeats, dim=0))
    return batch


def reconstruction_loss(z, truth, shot, read, mask=None):
    target = signed_gat(truth, shot, read)
    cut = (..., slice(8, -8), slice(8, -8))
    y, t = z[cut], target[cut]
    diff = y - t
    noise = torch.as_tensor(shot, device=y.device).reshape(-1, 1, 1, 1).sqrt()
    scale = 0.005 + 0.32 * noise + 0.025 * t.abs().mean((1, 2, 3), keepdim=True)
    if mask is not None:
        valid = mask[cut].float()
        mse = ((diff / scale).square() * valid).sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp_min(1)
        return torch.log1p(mse).mean()
    err = diff / scale
    grad = err.diff(dim=-1).abs().mean() + err.diff(dim=-2).abs().mean()
    loss = torch.log1p(err.square().mean((1, 2, 3))).mean() + 0.085 * grad
    # The radiometric objective uses the same inverse as inference, preserving HDR and sign.
    linear = signed_gat(y, shot, read, inverse=True)
    ideal = truth[cut]
    radiometric = (linear - ideal) / (
        0.004 + 0.09 * ideal.abs().mean((1, 2, 3), keepdim=True) + 0.4 * noise
    )
    return loss + 0.20 * torch.log1p(radiometric.square().mean((1, 2, 3))).mean()


def spectral_error(z, target):
    # Exact-target complex coefficients penalize both wrong phase and attenuated weak strands.
    y = target[..., 8:-8, 8:-8]
    z = z[..., 8:-8, 8:-8]
    h, w = y.shape[-2:]
    window = (
        torch.hann_window(h, device=y.device)[:, None] * torch.hann_window(w, device=y.device)[None]
    )

    def spectrum(t):
        return torch.fft.rfft2((t - t.mean((-2, -1), keepdim=True)) * window, norm="forward")

    source, estimate = spectrum(y), spectrum(z)
    fy, fx = torch.meshgrid(
        torch.fft.fftfreq(h, device=y.device), torch.fft.rfftfreq(w, device=y.device), indexing="ij"
    )
    radius = fy.square() + fx.square()
    eligible = (radius >= 0.045**2) & (radius <= 0.38**2)
    indices = source.abs().masked_fill(~eligible, 0).flatten(2).topk(16, dim=-1).indices
    t = source.flatten(2).gather(2, indices)
    e = estimate.flatten(2).gather(2, indices)
    return ((t - e).abs().mean(-1) / (0.00010 + t.abs().mean(-1))).clamp_max(8).mean()


def flat_residual_loss(z, truth, shot, read):
    """Measure grain on a known smooth surface after removing the exact latent slope."""
    from torch.nn import functional as F

    linear = signed_gat(z, shot, read, inverse=True)
    err = (linear - truth)[..., 12:-12, 12:-12]
    high = err - F.avg_pool2d(err, 11, 1, 5, count_include_pad=False)
    sigma = (shot * truth[..., 12:-12, 12:-12].clamp_min(0) + read).sqrt()
    unit = 2 / 65535 + sigma / 28
    return torch.log1p((high / unit).square().mean((1, 2, 3))).mean()


def optical_detail_loss(z, target, shot, read):
    """Compare spatial bands at the correct phase on a registered independent sharp target."""
    from torch.nn import functional as F

    gt = signed_gat(target, shot, read)[..., 8:-8, 8:-8]
    delta = z[..., 8:-8, 8:-8] - gt
    result = 0
    for width in (3, 7):
        detail = gt - F.avg_pool2d(gt, width, 1, width // 2, count_include_pad=False)
        residual = delta - F.avg_pool2d(delta, width, 1, width // 2, count_include_pad=False)
        energy = detail.square().mean((1, 2, 3))
        result = result + torch.log1p(residual.square().mean((1, 2, 3)) / (energy + 2e-6)).mean()
    return result / 2


def photographic_loss(z, gt, wb, matrix, colors, shot, read, native_sites):
    """Score radiance through the common scene transfer curve and supervised native CFA samples."""
    pred = signed_gat(z, shot, read, inverse=True)
    pred, target = (im[..., 8:-8, 8:-8] for im in (pred, gt))
    display_gain = wb[:, :, None, None]

    def tone(im):
        radiance = im * display_gain
        if matrix is not None:
            radiance = torch.bmm(matrix, radiance.flatten(2)).reshape_as(im)
        return linear_to_srgb(radiance)

    color_error = tone(pred) - tone(target)
    display_mse = color_error.square().mean((1, 2, 3))
    risk = torch.log1p(display_mse / 0.0035**2).mean()
    if native_sites:
        ideal = mosaic(target, colors)
        error = mosaic(pred, colors) - ideal
        sigma = (shot * ideal.clamp_min(0) + read).sqrt()
        normalized = error / (2 / 65535 + sigma + 0.0004 * ideal.abs())
        risk = risk + 0.35 * torch.log1p(normalized.square().mean((1, 2, 3))).mean()
    return risk


class Sources:
    def __init__(self, banks, pairs, compact=False):
        self.compact = compact
        self.banks = banks
        self.pairs = pairs
        self.index = {}
        self.verified = set()
        self.images = None
        self.current = None
        self.measured = None

    def batch(self, step, count, rng):
        if self.compact:
            epoch, within = divmod(step, 16 * len(self.banks))
            bank = self.banks[within // 16]
        else:
            epoch, within = divmod(step, 16 * 426)
            bank = self.banks[epoch % len(self.banks)]
        if bank not in self.index:
            receipt = json.loads((bank / "bank.json").read_text())
            if self.compact:
                parent = Path(receipt["parent_index"])
                if sha(parent) != receipt["parent_bank_sha256"]:
                    raise ValueError("Compact training bank parent changed")
                original = json.loads(parent.read_text())
                originals = {item["file"]: item for item in original["shards"]}
                if (
                    original["photo_sources"] != 90778
                    or original["procedural_sources"] != 18156
                    or any(originals.get(item["file"]) != item for item in receipt["shards"])
                ):
                    raise ValueError("Compact bank contains a shard outside the training pool")
            elif (
                receipt["photo_sources"] != 90778
                or receipt["procedural_sources"] != 18156
                or len(receipt["shards"]) != 426
            ):
                raise ValueError("Unexpected QI/procedural training pool")
            self.index[bank] = receipt
        entries = self.index[bank]["shards"]
        if self.compact:
            cycle, segment = divmod(epoch, len(entries))
            shuffle = np.random.default_rng(SEED + cycle).permutation(len(entries))
            offset = within % 16
        else:
            shuffle = np.random.default_rng(SEED + epoch).permutation(len(entries))
            segment, offset = divmod(within, 16)
        item = entries[shuffle[segment]]
        path = bank / item["file"]
        if self.current != path:
            if path not in self.verified:
                assert sha(path) == item["sha256"]
                self.verified.add(path)
            self.images = np.load(path, mmap_mode="r")
            self.current = path
        perm = np.random.default_rng(SEED + epoch * len(entries) + segment).permutation(
            len(self.images)
        )
        ix = perm[(16 * offset + np.arange(count)) % len(perm)]
        scene = torch.from_numpy(np.array(self.images[ix], copy=True)).cuda().int()
        return scene.rot90(int(rng.integers(4)), (1, 2))

    def camera(self, count, rng):
        if self.measured is None:
            receipt = json.loads((self.pairs / "index.json").read_text())
            self.measured = {}
            for key, h in receipt["files"].items():
                path = self.pairs / (key + ".npy")
                assert sha(path) == h
                self.measured[key] = np.load(path, mmap_mode="r")
        ix = rng.integers(len(self.measured["packed"]), size=count)
        return {k: torch.from_numpy(v[ix]).cuda() for k, v in self.measured.items()}


class PhysicsBatches:
    """Training-only photos, measured pairs and supersampled finite positive/negative controls."""

    def __init__(self, banks, pairs, compact=False, native_bank=None):
        self.sources = Sources(banks, pairs, compact)
        self.native_sources = Sources([native_bank], pairs) if native_bank else self.sources

    def batch(self, step, count, *, seed=938521, material=None):
        from demosaic.ca_optics import displacement

        rng = np.random.default_rng(seed + step)
        g = torch.Generator(device="cuda").manual_seed(seed + step)
        domain = (
            material
            or (
                "native",
                "optical",
                "paired",
                "wire",
                "native",
                "flat",
                "optical",
                "intervention",
                "native",
                "field",
                "paired",
                "native",
            )[step % 12]
        )
        n = count
        shot, read = PROFILES[int(rng.integers(len(PROFILES)))]
        shot *= 2 ** rng.uniform(-0.35, 0.35)
        read *= 2 ** rng.uniform(-0.35, 0.35)
        meta = {}
        frame = None
        mask = None
        if domain == "paired":
            p = self.sources.camera(n, rng)
            raw, c, wb, gt, mask, shot, read = (
                p[k]
                for k in (
                    "packed",
                    "colors",
                    "wb",
                    "sensor_reference",
                    "sensor_mask",
                    "shot",
                    "read",
                )
            )
            matrix = p.get("matrix", torch.eye(3, device="cuda").expand(n, -1, -1))
            size = raw.shape[-1] * 2
            field = raw.new_zeros(n, 4, size, size)
            truth = field
            available = raw.new_zeros(n, 1, 1, 1)
            sigma = raw.new_zeros(n, 3)
        else:
            pool = self.native_sources if domain in ("native", "flat") else self.sources
            scene = pool.batch(step, n, rng)
            if domain in ("optical", "field"):
                size = 96 if scene.shape[1] >= 240 else 64
                obs, field, c, wb, _, _, gt = observe(
                    scene,
                    g,
                    size=size,
                    metadata=meta,
                    noise_profile=(shot, read),
                    target_sigma_subtract=0.45,
                    target_headroom=True,
                    complex_lens=domain == "field",
                )
                raw = pack(obs[:, None])
                matrix = meta["camera_inverse"].inverse()
                center = meta["sensor_hw"].flip(1).float() / 2
                from demosaic.frame_geometry import sensor_frame
                frame = sensor_frame(meta["origin_xy"], meta["sensor_hw"], device=raw.device)
                delta = (meta["origin_xy"] - center)[:, :, None, None]
                axis = torch.arange(size, device=raw.device)
                y, x = torch.meshgrid(axis, axis, indexing="ij")
                dx, dy = displacement(
                    x + delta[:, :1],
                    y + delta[:, 1:],
                    center.norm(dim=1)[:, None, None, None],
                    meta["coefficients"],
                )
                truth = torch.stack((dx[:, 0], dy[:, 0], dx[:, 1], dy[:, 1]), 1)
                sigma = (
                    (meta["sensor_sigma"].square() - meta["target_sigma"].square())
                    .clamp_min(0)
                    .sqrt()
                )
                available = (torch.rand(n, 1, 1, 1, device="cuda", generator=g) > 0.35).float()
                field = field * available
            elif domain in ("wire", "intervention"):
                size = 128 if step % 2 else 160
                pairs = domain == "intervention"
                m = max(1, n // 2) if pairs else n
                warp, field, available, truth = training_lens(
                    m, size, g, device=scene.device, pairs=pairs, return_truth=True
                )
                frame = warp.sensor_frame
                if pairs:
                    shot, read = PROFILES[int(rng.integers(3, 8))]
                    raw, c, wb, matrix, gt, _ = intervention(
                        scene[:m],
                        size,
                        g,
                        (shot, read),
                        independent_color=True,
                        lens=warp,
                        metadata=meta,
                    )
                    raw = (raw.clamp(-0.025, 1) * 65535).round() / 65535
                else:
                    raw, c, wb, matrix, gt, shot, read, _ = wire_batch(
                        int(rng.integers(1 << 30)),
                        n,
                        size,
                        background=scene,
                        lens=warp,
                        metadata=meta,
                    )
                sigma = meta["sigma"]
            else:
                size = min(112, scene.shape[1])
                warp, field, available, truth = training_lens(
                    n, size, g, device=scene.device, return_truth=True
                )
                frame = warp.sensor_frame
                if domain == "native" and step % 3 != 0:
                    warp = None
                    field.zero_()
                    truth.zero_()
                raw, c, wb, gt, matrix = native(
                    scene,
                    size,
                    g,
                    shot,
                    read,
                    flat=domain == "flat",
                    return_matrix=True,
                    lens=warp,
                    natural_exposure=True,
                    sensor_radiance=True,
                )
                sigma = raw.new_zeros(n, 3)
        n = len(raw)
        box = lambda a: (
            torch.as_tensor(a, device=raw.device, dtype=torch.float32).reshape(-1).expand(n)
        )
        has_blur = (
            (torch.rand(n, 1, device=raw.device, generator=g) > 0.45)
            if domain != "paired"
            else torch.zeros(n, 1, device=raw.device, dtype=torch.bool)
        )
        supplied_sigma = torch.where(
            has_blur,
            (sigma * (0.85 + 0.30 * torch.rand(n, 1, device=raw.device, generator=g))),
            -1.0,
        )
        # Quantization follows the simulated ADC pedestal, before black subtraction.
        # The last code contains all pre-ADC values above its lower half-code edge.
        adc = {}
        if "adc_levels" in meta:
            step = 1 / (meta["adc_levels"] * (1 - meta["black"]))
            adc["white_cutoff"] = (1 - 0.5 * step).reshape(n, 1, 1, 1)
        return dict(
            raw=raw,
            colors=c,
            wb=wb,
            matrix=matrix,
            target=gt,
            mask=mask,
            shot=box(shot),
            read=box(read),
            field=field,
            truth_field=truth,
            available=available,
            sigma=sigma,
            blur_prior=supplied_sigma,
            domain=domain,
            **({"sensor_frame": frame} if frame is not None else {}),
            **adc,
        )
