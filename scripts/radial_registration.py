"""Fit one blind radial displacement per color by registering measured Bayer bands across a frame."""

import torch
from torch.nn import functional as F

from demosaic.cfa import unpack


def smooth(x, sigma):
    radius = round(3 * sigma)
    axis = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    g = (-0.5 * (axis / sigma).square()).softmax(0)
    c = x.shape[1]
    x = F.conv2d(
        F.pad(x, (radius, radius, 0, 0), mode="replicate"),
        g[None, None, None, :].expand(c, 1, 1, -1),
        groups=c,
    )
    return F.conv2d(
        F.pad(x, (0, 0, radius, radius), mode="replicate"),
        g[None, None, :, None].expand(c, 1, -1, 1),
        groups=c,
    )


def fit_frame(packed, colors, xy, shot, read, *, adaptive=True):
    """Joint robust Lucas-Kanade fit. The two radial terms and translation use native pixels."""
    n, _, h, w = packed.shape
    H, W = 2 * h, 2 * w
    if min(H, W) < 40:
        return packed.new_zeros(1, 2, 4)
    centers = xy.mean((-2, -1))
    samples = unpack(packed)
    masks = torch.stack(
        [unpack((colors == c)[:, :, None, None].expand_as(packed).float())[:, 0] for c in range(3)],
        1,
    )
    # Estimate bandpassed irradiance using only valid measurements of the corresponding color.
    weights = masks * (samples < 0.98)
    signal = samples * weights
    sigma2 = (shot * samples.clamp_min(0).mean((-2, -1), keepdim=True) + read).clamp_min(1e-10)
    y, x = torch.meshgrid(
        torch.arange(12, H - 12, 2, device=packed.device),
        torch.arange(12, W - 12, 2, device=packed.device),
        indexing="ij",
    )
    x, y = x.float(), y.float()
    sx, sy = centers.unbind(1)
    r2 = sx.square() + sy.square()
    coeff = packed.new_zeros(2, 4)
    for scale in (2.6, 1.35):
        low = smooth(signal, scale) / smooth(weights, scale).clamp_min(0.02)
        band = low - smooth(low, 2.5 * scale)
        green = band[:, 1:2, 12 : H - 12 : 2, 12 : W - 12 : 2]
        green = green - green.mean((-2, -1), keepdim=True)
        energy = green.square().mean((-2, -1), keepdim=True)
        green = green / (energy + 1e-12).sqrt()
        color = band[:, (0, 2)]
        gy, gx = torch.gradient(color, dim=(-2, -1))
        planes = torch.stack((color, gx, gy), 2).flatten(0, 1)
        for iteration in range(2):
            shift = coeff[None, :, :2] * torch.stack((torch.ones_like(r2), r2), 1)[:, None]
            dx, dy = (shift.sum(-1)[:, :, None] * centers[:, None, :] + coeff[None, :, 2:]).unbind(
                2
            )
            grid = torch.stack(
                (
                    (x + dx[:, :, None, None] + 0.5) * 2 / W - 1,
                    (y + dy[:, :, None, None] + 0.5) * 2 / H - 1,
                ),
                -1,
            ).flatten(0, 1)
            fitted = F.grid_sample(
                planes, grid, align_corners=False, padding_mode="border"
            ).reshape(n, 2, 3, *x.shape)
            values, gxw, gyw = fitted.unbind(2)
            values = values - values.mean((-2, -1), keepdim=True)
            sd = (values.square().mean((-2, -1), keepdim=True) + 1e-12).sqrt()
            values = values / sd
            corr = (values * green).mean((-2, -1), keepdim=True)
            # Color-changing edges and independent noise receive little leverage.
            support = (corr - 0.25).clamp_min(0).square() * energy / (energy + 0.25 * sigma2)
            err = green - values
            grad = torch.stack((gxw, gyw), 2) / sd[:, :, None]
            grad = grad - grad.mean((-2, -1), keepdim=True)
            grad = grad - values[:, :, None] * (grad * values[:, :, None]).mean(
                (-2, -1), keepdim=True
            )
            gxw, gyw = grad.unbind(2)
            radial = gxw * sx[:, None, None, None] + gyw * sy[:, None, None, None]
            jac = torch.stack((radial, radial * r2[:, None, None, None], gxw, gyw), -1)
            wt = support / (1 + (err / 0.65).square())
            J = jac.reshape(n, 2, -1, 4)
            weighted = J * wt.reshape(n, 2, -1, 1)
            patch_gram = weighted.transpose(-2, -1) @ J
            patch_rhs = weighted.transpose(-2, -1) @ err.reshape(n, 2, -1, 1)
            gram, rhs = patch_gram.sum(0), patch_rhs.sum(0)
            # A fixed absolute prior damps rank-deficient or flat exposures.
            ridge = torch.diag(packed.new_tensor([2.0, 6.0, 4.0, 4.0]))
            lhs = gram + ridge
            delta = torch.linalg.solve(lhs, rhs - ridge @ coeff[:, :, None])
            fitted = coeff + delta.squeeze(-1)
            if adaptive and scale == 1.35 and iteration == 1:
                # Every patch, rather than every correlated pixel, is one observation
                # for the uncertainty of the additional cubic and translation terms.
                scores = patch_rhs - patch_gram @ delta
                scores = scores - scores.mean(0)
                influence = torch.linalg.solve(lhs, scores)
                se = influence.square().sum(0).sqrt().squeeze(-1)
                active = fitted.abs() > 2 * se
                active[:, 0] = True
                mask = active.to(fitted.dtype)
                target = rhs + gram @ coeff[:, :, None]

                def constrained(mask):
                    left = lhs * mask[:, :, None] * mask[:, None, :] + torch.diag_embed(1 - mask)
                    return torch.linalg.solve(left, target * mask[:, :, None]).squeeze(-1)

                fitted = constrained(mask)
                # Re-estimate uncertainty under the reduced model, including the null.
                left = lhs * mask[:, :, None] * mask[:, None, :] + torch.diag_embed(1 - mask)
                scores = patch_rhs - patch_gram @ (fitted - coeff)[:, :, None]
                influence = torch.linalg.solve(left, (scores - scores.mean(0)) * mask[:, :, None])
                se = influence.square().sum(0).sqrt().squeeze(-1)
                return constrained(mask * (fitted.abs() > 2 * se))[None]
            step = delta.squeeze(-1)
            coeff = coeff + step / (step.abs().amax(1, keepdim=True) / 2.5).clamp_min(1)
    return coeff[None]
