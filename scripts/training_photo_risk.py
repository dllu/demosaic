"""Independent exposures of ordinary training photographs for linear and display-domain risk."""

import torch
from torch.nn import functional as F

from demosaic.cfa import mosaic
from demosaic.color import render
from demosaic.unified_gat import signed_gat


def repeat_photo(batch, generator):
    """Draw two independent exposures from each admitted clean camera target."""
    if batch["domain"] != "photo" or batch["mask"] is not None:
        raise ValueError("Repeat supervision requires exact ordinary camera radiance")
    batch = {
        key: value.repeat_interleave(2, dim=0) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    irradiance = mosaic(batch["target"], batch["colors"]).clamp_min(0)
    shot, read = (batch[key][:, None, None, None] for key in ("shot", "read"))
    photons = torch.poisson(irradiance / shot.clamp_min(1e-8), generator=generator) * shot
    signal = torch.where(shot > 0, photons, irradiance)
    noise = torch.randn(signal.shape, device=signal.device, generator=generator) * read.sqrt()
    batch["raw"] = (signal + noise).clamp(-0.025, 1)
    return batch


def repeat_risk(z, batch):
    """Average paired reconstruction risk per source before taking logarithms."""
    with torch.autocast(z.device.type, enabled=False):
        pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
        truth = batch["target"].float()
        per_source = []
        for a, b in (
            (pred, truth),
            (
                render(pred, batch["wb"], batch["matrix"]),
                render(truth, batch["wb"], batch["matrix"]),
            ),
        ):
            a, b = (v[..., 8:-8, 8:-8] for v in (a, b))
            error = (a - b).square().mean((1, 2, 3)).reshape(-1, 2).mean(-1)
            power = b.square().mean((1, 2, 3)).reshape(-1, 2).mean(-1)
            # Bound the dark limit by the 16-bit code width. The per-scene
            # normalization preserves gradients on dark but observable structure.
            floor = (2 / 65535) ** 2 + 1e-6 * power
            per_source.append(torch.log1p(error / floor).mean())
        return 0.5 * (per_source[0] + per_source[1])


def relative_reconstruction_risk(z, teacher, batch):
    """Upweight regions where the teacher has lower error against the same target."""
    with torch.autocast(z.device.type, enabled=False):
        rgb = signed_gat(z, batch["shot"], batch["read"], inverse=True)
        truth = batch["target"].float()
        valid = batch["mask"]
        domains = [(rgb, teacher.detach(), truth, valid)]
        if valid is None:
            display = [
                render(v, batch["wb"], batch["matrix"]) for v in (rgb, teacher.detach(), truth)
            ]
            domains.append((*display, None))
        losses = []
        for value, reference, target, mask in domains:
            cut = (..., slice(8, -8), slice(8, -8))
            error = torch.cat([(x - target)[cut].square() for x in (value, reference)], dim=1)
            if mask is not None:
                error = error * mask[cut].repeat(1, 2, 1, 1)
                density = F.avg_pool2d(mask[cut].float().mean(1, keepdim=True), 24, 16)
            else:
                density = 1
            # All RGB truth is valid on simulated exposures. A measured camera
            # pair supervises only the registered CFA sites with a reference.
            mse = F.avg_pool2d(error, 24, 16)
            student, mentor = (v.mean(1, keepdim=True) for v in mse.chunk(2, 1))
            floor = (2 / 65535) ** 2 * density + 1e-12
            excess = torch.log((student + floor) / (mentor + floor))
            risk = F.softplus(excess + 0.15, beta=2)
            if mask is None:
                losses.append(risk.mean())
            else:
                losses.append((risk * density).sum() / density.sum().clamp_min(1))
        return torch.stack(losses).mean()
