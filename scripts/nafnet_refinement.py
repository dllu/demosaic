"""Repeat, detail and edge scores for the matched General28 ablations."""

import torch
from torch.nn import functional as F

from demosaic.unified_gat import signed_gat


def flat_highpass(z, batch):
    """Penalize residual grain on known smooth synthetic camera RGB only."""
    if batch["domain"] != "flat" or batch.get("mask") is not None:
        raise ValueError("High-pass supervision needs an exact flat target")
    pred = signed_gat(z.float(), batch["shot"], batch["read"], inverse=True)
    err = pred - batch["target"]
    # Match the flat-null panel's sigma=4 Gaussian. Use only valid support so
    # a constant or slope never creates an artificial edge at the patch border.
    t = torch.arange(-16, 17, device=z.device, dtype=err.dtype)
    k = torch.softmax(-0.5 * (t / 4).square(), 0)
    blur = F.conv2d(err.flatten(0, 1)[:, None], k.view(1, 1, 1, -1))
    blur = F.conv2d(blur, k.view(1, 1, -1, 1)).unflatten(0, (-1, 3)).squeeze(2)
    hp = err[..., 16:-16, 16:-16] - blur
    green = hp[:, 1:2]
    chroma = hp[:, (0, 2)] - green

    # One robust cost per image and channel family, in linear DN16.
    def cost(x):
        return torch.log1p((x * (65535 / 4)).square().mean((1, 2, 3))).mean()

    return 0.5 * (cost(green) + cost(chroma))


def repeat_strata(target, shot, read):
    """Classify brightness and texture from clean camera RGB before adding noise."""
    level = F.avg_pool2d(target.mean(1, keepdim=True), 5, 1, 2, count_include_pad=False)
    var = target.clamp_min(0) * shot[:, None, None, None] + read[:, None, None, None]
    var = var + (2 / 65535) ** 2
    detail = target - F.avg_pool2d(target, 5, 1, 2, count_include_pad=False)
    energy = F.avg_pool2d((detail.square() / var).mean(1, keepdim=True), 5, 1, 2)
    bands = (level > 0.005).long() + (level > 0.04).long()
    group = 2 * bands + (energy > 0.04).long()
    mask = group == torch.arange(6, device=target.device)[None, :, None, None]
    return mask, var, group


def repeat_powers(result, clean, shot, read):
    """Per-bin pixel counts and RGB-averaged sums for independent physical sensor reads."""
    n = len(result)
    mask = repeat_strata(clean, clean.new_tensor([shot]), clean.new_tensor([read]))[0]
    err = result - clean
    variance = err.var(0, correction=1)
    # Correct the finite-sample contribution to squared mean error.
    bias = err.mean(0).square() - variance / n
    fields = torch.stack((torch.ones_like(bias), variance, bias, err.square().mean(0))).mean(1)
    return mask[0, :, 12:-12, 12:-12].float().flatten(1) @ fields[:, 12:-12, 12:-12].flatten(1).T


def repeat_groups(z, batch):
    """Use one target per independent read group and estimate random and mean errors separately."""
    count = 2 if batch.get("paired_detail") else 4
    if len(z) != 4 or (count == 4 and batch["domain"] != "repeat"):
        raise ValueError("Expected four independent reads or two reads of two states")
    shot, read = batch["shot"], batch["read"]
    target = batch["target"][::count]
    pred = signed_gat(z.float(), shot, read, inverse=True).reshape(-1, count, *z.shape[1:])
    mask, var, group = repeat_strata(target, shot[::count], read[::count])
    mask = mask[..., 8:-8, 8:-8].float()
    size = mask.sum((-2, -1))
    # Thin or absent strata cannot receive the weight of a full exposure band.
    support = (size / 64).clamp_max(1)
    err = (pred - target[:, None]) / var.sqrt()[:, None]
    err = err[..., 8:-8, 8:-8]
    mean = err.mean(1)
    variance = err.var(1, correction=1)
    smooth = (group[..., 8:-8, 8:-8] % 2 == 0).float()
    # Mean error protects real detail. Put the additional repeat penalty
    # principally on flat areas. The coarse term catches coherent fluctuations.
    pooled = F.avg_pool2d(err.flatten(0, 1), 4).unflatten(0, (-1, count))
    coarse = F.interpolate(pooled.var(1, correction=1), size=mean.shape[-2:])
    risk = mean.square() + (0.25 + 0.75 * smooth) * (variance + 4 * coarse)
    per_group = (mask * risk.mean(1, keepdim=True)).sum((-2, -1)) / size.clamp_min(1)
    # Detached bounded reweighting, with no moving statistics to lose on resume.
    cost = torch.log1p(per_group)
    baseline = (cost * support).sum(1, keepdim=True) / support.sum(1, keepdim=True).clamp_min(1)
    weights = support * ((cost.detach() + 0.01) / (baseline.detach() + 0.01)).clamp(0.5, 2)
    return ((cost * weights).sum(1) / weights.sum(1).clamp_min(1)).mean()


def normal_profiles(pred, target, shot, read):
    """Score the worst 5% of short RGB profiles sampled along clean edge normals."""
    # Sample one strong edge per 8x8 cell instead of letting a long diagonal
    # occupy every slot. Use the highest-energy color even at isoluminant edges.
    dy, dx = torch.gradient(target, dim=(-2, -1))
    power = dx.square() + dy.square()
    strongest, channel = power.max(1, keepdim=True)
    _, sites = F.max_pool2d(strongest[..., 8:-8, 8:-8], 8, 8, return_indices=True)
    h, w = target.shape[-2:]
    y, x = (sites // (w - 16) + 8).flatten(1), (sites % (w - 16) + 8).flatten(1)
    index = y * w + x

    def component(v):
        return v.gather(1, channel).flatten(1).gather(1, index)

    gx, gy = component(dx), component(dy)
    norm = (gx.square() + gy.square()).clamp_min(1e-16).sqrt()
    t = torch.arange(-4, 5, device=pred.device, dtype=pred.dtype)
    col = x[..., None] + (gx / norm)[..., None] * t
    row = y[..., None] + (gy / norm)[..., None] * t
    grid = torch.stack((2 * col / (w - 1) - 1, 2 * row / (h - 1) - 1), -1)
    actual = F.grid_sample(pred, grid, align_corners=True)
    truth = F.grid_sample(target, grid, align_corners=True)
    lo, hi = truth.amin(-1, keepdim=True), truth.amax(-1, keepdim=True)
    span = hi - lo
    noise = (truth.clamp_min(0) * shot[:, None, None, None] + read[:, None, None, None]).sqrt()
    noise = noise.mean(-1, keepdim=True) + 2 / 65535
    weight = span.square() / (span.square() + 16 * noise.square() + 1e-6)
    excess = ((actual - hi).relu() + (lo - actual).relu() - 0.004 * span).relu()
    ringing = torch.log1p((excess / (0.01 * span + 0.25 * noise)).square()).amax(-1)
    # Penalize displaced and widened transitions even when they stay in range.
    error = (actual - truth) / (span + 2 * noise)
    shape = error.square().mean(-1) + error.diff(dim=-1).square().mean(-1)

    # First two moments of the absolute slope also measure the transition
    # location and spread. Keep the direct shape term for multiedge profiles.
    def moments(values):
        slope = values.diff(dim=-1).abs()
        mass = slope / slope.sum(-1, keepdim=True).clamp_min(noise)
        center = (mass * (t[:-1] + 0.5)).sum(-1, keepdim=True)
        variance = (mass * (t[:-1] + 0.5 - center).square()).sum(-1)
        return center.squeeze(-1), (variance + 0.01).sqrt()

    x, width = moments(actual)
    ref, ref_width = moments(truth)
    shift = (x - ref).square() + (width - ref_width).square()
    cost = (weight.squeeze(-1) * (ringing + torch.log1p(16 * shape + shift))).amax(1)
    return cost.topk(max(1, (cost.shape[1] + 19) // 20), dim=1).values.mean()


def optical_tail(z, stages, batch):
    """Use the same sharp target on the unbounded proposal and final output."""
    if not batch.get("shared_psf"):
        raise ValueError("Edge profiles require a shared exposure")
    n = len(z) // 2
    shot, read = batch["shot"][n:], batch["read"][n:]
    target = batch["target"][n:]

    def risk(x):
        image = signed_gat(x[n:].float(), shot, read, inverse=True)
        return normal_profiles(image, target, shot, read)

    return 0.75 * risk(z) + 0.25 * risk(stages["proposal"])


class WideMean(torch.nn.Module):
    """128 sensor pixels on the unchanged 32-pixel grid for the Pairs28 replay."""

    def __init__(self, stride):
        super().__init__()
        self.window = stride

    def forward(self, x):
        s = self.window
        return F.avg_pool2d(x, 4 * s, s, padding=3 * s // 2, count_include_pad=False)


def widen_pool(model):
    from demosaic.sensor_architecture import OverlappingMean

    means = [(k, m) for k, m in model.named_modules() if isinstance(m, OverlappingMean)]
    if len(means) != 28 or any(m.window not in (2, 4, 8, 16, 32) for _, m in means):
        raise ValueError("Expected a 28-block overlapping sensor trunk")
    for key, layer in means:
        model.set_submodule(key, WideMean(layer.window))
