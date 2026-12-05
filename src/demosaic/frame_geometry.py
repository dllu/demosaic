"""Low-order lateral CA in coordinates of the visible sensor, shared across tiles."""

import torch
from torch.nn import functional as F

from .cfa import pack


def sensor_frame(origins_xy, sensor_hw, *, device):
    xy = torch.as_tensor(origins_xy, device=device, dtype=torch.float32).reshape(-1, 2)
    hw = torch.as_tensor(sensor_hw, device=device, dtype=torch.float32).reshape(-1, 2)
    center = hw.flip(1) / 2
    scale = center.norm(dim=1, keepdim=True).clamp_min(1).reciprocal()
    return torch.cat(((xy - center) * scale, scale.expand(len(xy), 1)), 1)


def coordinates(frame, height, width):
    step = frame[:, 2:, None, None]
    x = frame[:, :1, None, None] + torch.arange(width, device=frame.device) * step
    y = frame[:, 1:2, None, None] + torch.arange(height, device=frame.device)[:, None] * step
    return torch.cat((x.expand(-1, -1, height, -1), y.expand(-1, -1, -1, width)), 1)


def radial_field(coefficients, xy):
    """Two radial terms and a regularized translation for each color relative to green."""
    radius2 = xy.square().sum(1, keepdim=True)
    a, b, tx, ty = coefficients.unbind(-1)
    gain = a[..., None, None] + b[..., None, None] * radius2
    translation = torch.stack((tx, ty), 2)[..., None, None]
    return (gain[:, :, None] * xy[:, None] + translation).flatten(1, 2)


def fit_radial(observed, xy, evidence, *, whole_frame=False, regularize_by_evidence=False):
    """Robust weighted regression of Bayer displacement, in native pixels.

    Each sample is one local estimate. A whole frame shares coefficients across
    samples from every tile. A single training crop fits its own two color fields.
    """
    with torch.autocast(observed.device.type, enabled=False):
        flow = F.adaptive_avg_pool2d(observed.float(), 4).reshape(-1, 2, 2, 16).transpose(2, 3)
        pos = F.adaptive_avg_pool2d(xy.float(), 4).flatten(2).transpose(1, 2)
        weight = F.adaptive_avg_pool2d(evidence.float(), 4).reshape(-1, 16)
        if whole_frame:
            flow = flow.transpose(0, 1).reshape(1, 2, -1, 2)
            pos, weight = pos.reshape(1, -1, 2), weight.reshape(1, -1)
        rad3 = pos * pos.square().sum(-1, keepdim=True)
        identity = torch.eye(2, device=pos.device).expand(*pos.shape[:-1], 2, 2)
        design = torch.cat((pos[..., None], rad3[..., None], identity), -1)[:, None]
        base = weight[:, None].expand_as(flow[..., 0]).clamp_min(0)
        rank_prior = torch.diag(pos.new_tensor([0.0015, 0.008, 0.09, 0.09]))
        w = base
        for _ in range(2):
            weighted = design * w[..., None, None]
            gram = torch.einsum("bcndi,bcndj->bcij", design, weighted)
            rhs = torch.einsum("bcndi,bcnd->bci", weighted, flow)
            mass = (
                base.sum(-1)[..., None, None].clamp_min(1)
                if regularize_by_evidence
                else pos.shape[1]
            )
            ridge = rank_prior * mass + 1e-5 * torch.eye(4, device=pos.device)
            coeff = torch.linalg.solve(gram + ridge, rhs.unsqueeze(-1)).squeeze(-1)
            residual = (design @ coeff[:, :, None, :, None]).squeeze(-1) - flow
            w = base / (1 + residual.square().sum(-1).detach() / 0.60**2)
        return coeff


@torch.no_grad()
def measure_frame(model, raw, colors, sensor_hw, origin_xy, device):
    """Estimate one blind lens for the frame using a stratified sample of Bayer patches."""
    h, w = raw.shape
    side = min(112, h // 2 * 2, w // 2 * 2)
    if side < 8:
        return torch.zeros(1, 2, 4, device=device)

    def positions(n, full, offset):
        # Keep the sample grid anchored when a caller supplies a cropped sensor view.
        # Use cell centers so removing a narrow edge strip preserves all samples.
        if full > 4 * side:
            global_starts = ((torch.arange(7) + 0.5) * (full - side) / 14).round().long() * 2
            local = global_starts - offset
            local = local[(local >= 0) & (local + side <= n)]
            if len(local):
                return (local // 2 * 2).unique().tolist()
        return (torch.linspace(0, (n - side) // 2, 7).round().long().unique() * 2).tolist()

    ys = positions(h, sensor_hw[0], origin_xy[1])
    xs = positions(w, sensor_hw[1], origin_xy[0])
    patches = [(y, x) for y in ys for x in xs]
    estimates, coords, weights = [], [], []
    for start in range(0, len(patches), 8):
        group = patches[start : start + 8]
        packed = pack(
            torch.stack([raw[y : y + side, x : x + side] for y, x in group])[:, None].to(device)
        )
        frame = sensor_frame(
            [(x + origin_xy[0], y + origin_xy[1]) for y, x in group], sensor_hw, device=device
        )
        flow, evidence = model.calibration_samples(
            packed, colors.reshape(1, 4).expand(len(group), -1)
        )
        estimates.append(F.adaptive_avg_pool2d(flow, 4))
        coords.append(F.adaptive_avg_pool2d(coordinates(frame, side, side), 4))
        weights.append(F.adaptive_avg_pool2d(evidence, 4))
    return fit_radial(
        torch.cat(estimates),
        torch.cat(coords),
        torch.cat(weights),
        whole_frame=True,
        regularize_by_evidence=getattr(model, "evidence_weighted_ridge", False),
    )
