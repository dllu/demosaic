"""Train a single Bayer-to-RGB network from random weights, with exact signed-GAT supervision."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from safetensors.torch import save_file
from spectral_interventions import intervention
from train_sensor_optics import occluding_wire_background
from train_spectral_ca import PROFILES
from train_supported_ca import wire_batch

from demosaic.ca_optics import observe
from demosaic.cfa import PATTERNS, color_indices, mosaic, pack
from demosaic.data import camera_pair
from demosaic.unified_gat import UnifiedGAT, signed_gat

SEED = 730319
DOMAINS = (
    "native",
    "optical",
    "native",
    "wire",
    "paired",
    "field",
    "native",
    "flat",
    "native",
    "occlusion",
    "paired",
    "native",
    "optical",
    "intervention",
    "native",
    "wire",
)


def native(scene, size, g, shot, read, flat=False, repeats=1):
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
    clean, gt = camera_pair(
        rgb * 2 ** (-3.5 + 6 * draw(1, 1, 1)), inv, w, reconstruct_highlights=True
    )
    c = torch.stack([color_indices(p, device=scene.device) for p in PATTERNS])[
        torch.randint(4, (b,), device=scene.device, generator=g)
    ]
    sites = mosaic(clean, c).clamp_min(0)
    if repeats > 1:
        sites, c, w, gt = (v.repeat_interleave(repeats, dim=0) for v in (sites, c, w, gt))
    raw = torch.poisson(sites / shot, generator=g) * shot if shot > 0 else sites
    raw = raw + torch.randn(raw.shape, device=scene.device, generator=g) * math.sqrt(read)
    return (raw.clamp(-0.025, 1) * 65535).round() / 65535, c, w, gt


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


def noise_weighted_risk(z, truth, shot, read, repeats):
    """Measure clean-target error in detector-noise units and paired-draw variance in quiet regions."""
    import torch.nn.functional as F

    rgb = truth[..., 8:-8, 8:-8]
    pred = z[..., 8:-8, 8:-8]
    target = signed_gat(rgb, shot, read)
    sigma = (shot * rgb.clamp_min(0) + read).sqrt()
    # A finite difference remains defined across the signed root's low-photon endpoint.
    local_noise = (signed_gat(rgb + sigma, shot, read) - signed_gat(rgb - sigma, shot, read)) * 0.5
    unit = 0.0008 + 0.70 * local_noise + 0.0015 * target.abs()
    error = (pred - target) / unit
    risk = torch.log1p(error.square().mean((1, 2, 3))).mean()
    if repeats == 2:
        pooled = F.avg_pool2d(target, 5, 1, 2, count_include_pad=False)
        detail = F.avg_pool2d((target - pooled).abs(), 5, 1, 2, count_include_pad=False)
        quiet = (unit / (unit + 2 * detail))[::2]
        change = (pred[::2] - pred[1::2]) / unit[::2]
        risk = risk + 0.30 * torch.log1p((quiet * change.square()).mean((1, 2, 3))).mean()
    return risk


def flat_residual_loss(z, truth, shot, read):
    """Measure grain on a known smooth surface after removing the exact latent slope."""
    from torch.nn import functional as F

    linear = signed_gat(z, shot, read, inverse=True)
    err = (linear - truth)[..., 12:-12, 12:-12]
    high = err - F.avg_pool2d(err, 11, 1, 5, count_include_pad=False)
    sigma = (shot * truth[..., 12:-12, 12:-12].clamp_min(0) + read).sqrt()
    unit = 2 / 65535 + sigma / 28
    return torch.log1p((high / unit).square().mean((1, 2, 3))).mean()


@torch.no_grad()
def fold_duplicate_inputs(weight):
    """Preserve the output while freeing three inputs that previously duplicated aligned colors."""
    extra = weight[:, 22:25].clone()
    weight[:, 4].add_(extra[:, 0])
    weight[:, 5].add_(extra[:, 1], alpha=0.5)
    weight[:, 6].add_(extra[:, 1], alpha=0.5)
    weight[:, 7].add_(extra[:, 2])
    weight[:, 22:25].zero_()


def matched_wire_controls(raw, target, colors, wb, shot, read, gen):
    """Capture negative controls at the positive wires' own exposure, chromaticity and noise."""
    n = max(1, len(raw) // 2)
    h, w = target.shape[-2:]
    y, x = torch.meshgrid(
        torch.linspace(-0.5, 0.5, h, device=raw.device),
        torch.linspace(-0.5, 0.5, w, device=raw.device),
        indexing="ij",
    )
    slope = torch.rand(n, 2, 1, 1, device=raw.device, generator=gen) - 0.5
    sky = target[:n].mean((-2, -1), keepdim=True) * (1 + slope[:, :1] * x + slope[:, 1:] * y)
    clean = mosaic(sky, colors[:n])
    noise = torch.randn(clean.shape, device=raw.device, generator=gen) * math.sqrt(read)
    observed = torch.poisson(clean.clamp_min(0) / shot, generator=gen) * shot + noise
    return (
        torch.cat((raw, observed)),
        torch.cat((target, sky)),
        torch.cat((colors, colors[:n])),
        torch.cat((wb, wb[:n])),
    )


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=90000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="Run finite optimizer steps without publishing an endpoint",
    )
    p.add_argument(
        "--banks",
        type=Path,
        nargs="+",
        default=[
            Path(".cache/ca-direct-v1/bank0"),
            Path(".cache/ca-direct-v1/bank1"),
            Path(".cache/unified-gat-v1/bank2"),
        ],
    )
    p.add_argument("--pairs", type=Path, default=Path(".cache/unified-gat-v1/pairs"))
    p.add_argument(
        "--compact", action="store_true", help="Interleave verified subsets of the full banks"
    )
    p.add_argument(
        "--handoff", type=Path, help="Continue raw weights, EMA and optimizer on a new host"
    )
    p.add_argument("--handoff-sha256", help="Full training-state digest for a handoff")
    p.add_argument(
        "--until", type=int, help="Save a transferable training state at this intermediate update"
    )
    p.add_argument(
        "--repeat-risk",
        action="store_true",
        help="Use independently redrawn exposures, calibrated noise loss and known zero-CA fields",
    )
    p.add_argument(
        "--finite-support",
        action="store_true",
        help="Use larger finite patterns, paired complex contrast and true flat residuals",
    )
    p.add_argument(
        "--noise-contrasts",
        action="store_true",
        help="Condition the stem on signed-GAT contrast in units of detector noise",
    )
    p.add_argument(
        "--matched-controls",
        action="store_true",
        help="Pair positive wire supervision with identically conditioned negative surfaces",
    )
    args = p.parse_args()
    if args.matched_controls and not args.finite_support:
        p.error("--matched-controls requires --finite-support")
    if args.repeat_risk and args.finite_support:
        p.error("Choose one loss recipe")
    if bool(args.handoff) != bool(args.handoff_sha256):
        p.error("--handoff requires its independently recorded SHA256")
    if args.until and (args.benchmark or not 0 < args.until < args.steps):
        p.error("--until must be a training update before the final scheduled update")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = (
        UnifiedGAT(noise_contrasts=args.noise_contrasts)
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    params, averages = list(model.parameters()), list(ema.parameters())
    opt = torch.optim.AdamW(params, lr=0.0007, weight_decay=0.0001, fused=True)
    sources = Sources(args.banks, args.pairs, args.compact)
    config = {
        "seed": SEED,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "banks": [str(p) for p in args.banks],
        "domains": list(DOMAINS),
        "model": sha(Path("src/demosaic/unified_gat.py")),
        "trainer": sha(Path(__file__)),
        "measured_manifest": sha(
            Path(
                ".cache/current-quality-20261023-v1/paired-reference-outliers-v1/work/cleaned-train32-v1/manifest.json"
            )
        ),
        "training_split": sha(Path("configs/ca-corpus.json")),
    }
    config["noise_contrasts"] = args.noise_contrasts
    if args.compact:
        config["compact_bank_sha256"] = [sha(path / "bank.json") for path in args.banks]
    if args.handoff:
        config["handoff_sha256"] = args.handoff_sha256
    if args.repeat_risk:
        config["objective"] = (
            "paired redraws, noise-weighted risk and independent prior availability"
        )
    if args.finite_support:
        config["objective"] = (
            "finite-pattern differences and flat-field noise scaled by detector sigma"
        )
    if args.matched_controls:
        config["controls"] = (
            "same-exposure negative surfaces, varying illuminants, registered optical bands"
        )
    start, elapsed, counts, history = 0, 0, {}, []
    resume = out / "resume.pt"
    if (resume.exists() or args.handoff) and not args.benchmark:
        origin = resume if resume.exists() else args.handoff
        if origin == args.handoff and sha(origin) != args.handoff_sha256:
            raise ValueError("Remote training handoff SHA256 mismatch")
        old = torch.load(origin, map_location="cuda", weights_only=True)
        if origin == resume:
            if old["config"] != config:
                raise ValueError("Resume recipe or code changed")
        else:
            # The earlier state uses the same tensor layout and U-Net, with redundant color
            # inputs in three channels. Fold those channels exactly when changing input basis.
            old_model = old["config"]["model"]
            approved_model = "927e72f847ff1f9df321b349b58b5ac21655dd23fab3d16120ad413be7f7f68d"
            if old_model not in {config["model"], approved_model}:
                raise ValueError("Handoff is from an unknown backbone")
            if old["config"].get("noise_contrasts") and not args.noise_contrasts:
                raise ValueError("Cannot remove learned noise contrasts on handoff")
            for key in ("seed", "domains", "training_split", "measured_manifest"):
                if old["config"][key] != config[key]:
                    raise ValueError(f"Incompatible handoff {key}")
            if old["step"] >= args.steps:
                raise ValueError("The handoff already reached the requested update budget")
        for net, key in [(model, "raw"), (ema, "ema")]:
            net.load_state_dict(old[key])
        opt.load_state_dict(old["optimizer"])
        if args.noise_contrasts and not old["config"].get("noise_contrasts"):
            for net in (model, ema):
                fold_duplicate_inputs(net.stem.weight)
            # Adam retains diagonal moments only. Start this reparameterized tensor's
            # moment estimates afresh and retain every other tensor's optimizer state.
            opt.state.pop(model.stem.weight, None)
        start, elapsed, counts, history = old["step"], old["seconds"], old["counts"], old["history"]
        del old
    tick = time.monotonic()
    limit = args.benchmark or args.until or args.steps
    if start >= limit:
        raise ValueError("Training state has already reached the requested phase boundary")
    for i in range(start, limit):
        rng = np.random.default_rng(SEED + i)
        gen = torch.Generator(device="cuda").manual_seed(SEED + i)
        domain = DOMAINS[i % len(DOMAINS)]
        n = args.batch_size
        noise = PROFILES[rng.integers(len(PROFILES))]
        shot, read = (value * (2 ** rng.uniform(-0.45, 0.45)) for value in noise)
        field, mask, present = None, None, None
        repeats = 1
        if domain == "paired":
            b = sources.camera(n, rng)
            raw, c, wb, gt, mask, shot, read = (
                b[k]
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
        else:
            if domain in ("wire", "intervention"):
                n = max(2, n // 2)
            scene = sources.batch(i, n, rng)
            wide = scene.shape[1] >= 268
            if domain in ("optical", "field", "occlusion"):
                size = 112 if wide else 64
                scene = occluding_wire_background(scene, gen) if domain == "occlusion" else scene
                obs, field, c, wb, _, _, gt = observe(
                    scene,
                    gen,
                    size=size,
                    noise_profile=(shot, read),
                    target_sigma_subtract=0.45,
                    target_headroom=True,
                    complex_lens=domain != "optical",
                )
                raw = pack(obs[:, None])
                present = (torch.rand(n, 1, 1, 1, device="cuda", generator=gen) >= 0.28).float()
                field = field * present
            elif domain == "wire":
                size = 224 if args.finite_support and i % 32 < 16 else 160
                raw, c, wb, _, gt, shot, read, _ = wire_batch(
                    int(rng.integers(1 << 30)), n, size, background=scene
                )
            elif domain == "intervention":
                size = 224 if args.finite_support else 160
                shot, read = PROFILES[int(rng.integers(3, 8))]
                raw, c, wb, _, gt, interior = intervention(
                    scene[: max(1, n // 2)], size, gen, (shot, read), independent_color=True
                )
            else:
                size = 128 if i > 12000 else 96
                y, x = rng.integers(0, scene.shape[1] - size + 1, size=2)
                if args.repeat_risk and (domain == "flat" or i % 16 in (2, 8)):
                    repeats = 2
                    scene = scene[: max(1, n // repeats)]
                raw, c, wb, gt = native(
                    scene[:, y : y + size, x : x + size],
                    size,
                    gen,
                    shot,
                    read,
                    flat=domain == "flat",
                    repeats=repeats,
                )
        if args.repeat_risk and field is None and domain != "paired":
            # A known ideal lens and an unknown lens can observe the very same sharp scene.
            present = torch.rand(len(raw) // repeats, 1, 1, 1, device="cuda", generator=gen) > 0.5
            present = present.float().repeat_interleave(repeats, dim=0)
        positive = len(raw)
        if args.matched_controls and domain in ("wire", "intervention"):
            # WB describes illumination and cannot identify which synthetic experiment produced a patch.
            group = len(raw) // 2 if domain == "intervention" else len(raw)
            wb = 2 ** (torch.rand(group, 3, device="cuda", generator=gen) * 2.45 - 0.55)
            wb[:, 1] = 1
            if domain == "intervention":
                wb = torch.cat((wb, wb))
            else:
                raw, gt, c, wb = matched_wire_controls(raw, gt, c, wb, shot, read, gen)
        model.set_noise(shot, read)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(raw, None, c, wb, lens_offsets=field, prior_present=present, return_gat=True)
        loss = reconstruction_loss(z, gt, shot, read, mask)
        if args.repeat_risk and mask is None:
            loss = loss + 0.55 * noise_weighted_risk(z, gt, shot, read, repeats)
        if args.matched_controls and domain == "wire":
            loss = loss + 1.5 * flat_residual_loss(z[positive:], gt[positive:], shot, read)
        if args.matched_controls and domain in ("optical", "field", "occlusion"):
            loss = loss + 0.90 * optical_detail_loss(z, gt, shot, read)
        if args.finite_support and domain == "flat":
            loss = loss + 1.8 * flat_residual_loss(z, gt, shot, read)
        if args.finite_support and domain == "native":
            loss = loss + 0.18 * noise_weighted_risk(z, gt, shot, read, 1)
        if domain in ("wire", "intervention"):
            target_z = signed_gat(gt, shot, read)
            coefficient = 1.65 if args.finite_support else 0.45
            loss = loss + coefficient * spectral_error(z[:positive], target_z[:positive])
        if domain == "intervention":
            expected = signed_gat(gt, shot, read)
            if args.finite_support:
                baseline, changed = z.chunk(2)
                blank, inserted = expected.chunk(2)
                loss = loss + 1.5 * spectral_error(changed - baseline, inserted - blank)
            diff = (z - expected).chunk(2)
            residual = (diff[1] - diff[0])[..., 10:-10, 10:-10]
            true_change = (expected.chunk(2)[1] - expected.chunk(2)[0])[..., 10:-10, 10:-10]
            scale = 0.003 + true_change.square().mean((1, 2, 3), keepdim=True).sqrt()
            loss = (
                loss
                + 0.12
                * (
                    (residual / scale).abs() * (1.0 + 2.0 * (1 - interior[..., 10:-10, 10:-10]))
                ).mean()
            )
        t = max(0, i - 1000) / max(1, args.steps - 1000)
        lr = 0.00048 * min(1, (i + 1) / 800) * (0.055 + 0.945 * (1 + math.cos(math.pi * t)) / 2)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        except RuntimeError as error:
            raise RuntimeError(
                f"Nonfinite gradient at step {i + 1} in {domain}, loss={float(loss.detach())}"
            ) from error
        opt.step()
        torch._foreach_lerp_(averages, [v.detach() for v in params], max(0.001, 1 / (i + 1)))
        counts[domain] = counts.get(domain, 0) + len(raw)
        step = i + 1
        if step in (1, 16, 64) or step % 250 == 0 or step == limit:
            scalar = float(loss.detach())
            if not math.isfinite(scalar):
                raise ValueError("Nonfinite loss")
            rec = {
                "step": step,
                "seconds": elapsed + time.monotonic() - tick,
                "domain": domain,
                "loss": scalar,
                "lr": lr,
                "examples": sum(counts.values()),
            }
            history.append(rec)
            print(json.dumps(rec), flush=True)
        if not args.benchmark and (step % 1000 == 0 or step == limit):
            state = {
                "config": config,
                "step": step,
                "seconds": history[-1]["seconds"],
                "raw": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": opt.state_dict(),
                "history": history,
                "counts": counts,
            }
            torch.save(state, resume.with_suffix(".tmp"))
            os.replace(resume.with_suffix(".tmp"), resume)
            if step % 5000 == 0 or step == limit:
                weight = out / f"ema-{step:06}.safetensors"
                save_file(
                    {k: v.cpu().contiguous() for k, v in ema.state_dict().items()},
                    weight.with_suffix(".tmp"),
                    metadata={
                        "architecture": "UnifiedGAT",
                        "weights": "EMA",
                        "step": str(step),
                        "initialization": "random",
                        "input_basis": "noise-contrast" if args.noise_contrasts else "color-dc",
                    },
                )
                os.replace(weight.with_suffix(".tmp"), weight)
    if not args.benchmark and not args.until:
        record = {
            "experiment": "unified-gat-v1",
            "parent": "random initialization",
            "weights": "EMA",
            "updates": step,
            "examples": sum(counts.values()),
            "counts": counts,
            "seconds": history[-1]["seconds"],
            "parameters": sum(p.numel() for p in params),
            "checkpoint_sha256": sha(weight),
            "config": config,
            "bank_sha256": [sha(p / "bank.json") for p in args.banks],
            "paired_cache_sha256": sha(args.pairs / "index.json"),
            "history": history,
        }
        (out / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
