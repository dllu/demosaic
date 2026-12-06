"""Use a reference-white teacher only where its camera target agrees with physical radiance."""

import torch
from torch.nn import functional as F


def imitation_weight(step, interval):
    start, end = interval
    return min(1.0, max(0.0, (end - step) / (end - start)))


@torch.no_grad()
def supported_teacher_sites(batch, width=8):
    raw = batch["raw"]
    clipped = (raw >= batch["saturation_cutoff"]).any(1, keepdim=True)
    excluded = F.interpolate(clipped.float(), scale_factor=2, mode="nearest").bool()
    observed = batch.get("mask")
    if observed is None:
        with torch.autocast(raw.device.type, enabled=False):
            rgb = torch.einsum(
                "bij,bjhw->bihw", batch["matrix"].float(),
                batch["target"].float() * batch["wb"].float()[:, :, None, None],
            )
        outside_white = (rgb > 1 + 1e-5) | (rgb < -1e-5)
        excluded = excluded | outside_white.any(1, keepdim=True)
    h, w = excluded.shape[-2:]
    blocks = F.max_pool2d(excluded.float(), width, width, ceil_mode=True)
    valid = ~F.interpolate(blocks, scale_factor=width, mode="nearest")[..., :h, :w].bool()
    return valid if observed is None else valid & observed.bool()


def masked_imitation(student, teacher, valid, scale):
    interior = (..., slice(8, -8), slice(8, -8))
    error = (student - teacher)[interior]
    keep = valid[interior].expand_as(error)
    count = keep.sum((1, 2, 3))
    mse = torch.where(keep, error, 0).square().sum((1, 2, 3)) / count.clamp_min(1)
    return torch.log1p(mse / scale.square()).mean()
