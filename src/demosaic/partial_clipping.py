"""Estimate flat, partly clipped sensor channels from their local clipping probability."""

import math

import numpy as np
import torch
from torch.nn import functional as F

BLOCK_SIZE = 512


def _offset_grid(rgb, raw, colors, sigma):
    height, width = raw.shape
    extra_h, extra_w = -height % 8, -width % 8
    phases = F.pixel_unshuffle(raw[None, None], 2)
    phases = F.pad(phases, (2, extra_w // 2 + 2, 2, extra_h // 2 + 2), mode="replicate")
    rgb = F.pad(rgb[None], (4, extra_w + 4, 4, extra_h + 4), mode="replicate")
    sites = torch.cat(
        [rgb[:, c : c + 1, i // 2 :: 2, i % 2 :: 2] for i, c in enumerate(colors)], dim=1
    )

    def pool(x):
        return F.avg_pool2d(x, kernel_size=8, stride=4)

    # At sensor white the Poisson + read variance is shot + read. Under the
    # local Gaussian approximation P(clipped) = Phi((mean - 1) / sigma).
    fraction = pool((phases >= 1 - 1e-6).float())
    z = torch.special.ndtri(fraction.clamp(0.02, 0.98))
    estimated_mean = 1 + sigma * z
    # The expected deficit E[max(1-X,0)] also depends on the unclipped
    # samples. Reject mixed bright/dark edges and miscalibrated white levels.
    expected = torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi) - z * (1 - fraction)
    mismatch = (pool((1 - phases).clamp_min(0)) / sigma - expected).abs()
    weight = ((fraction - 0.08) / 0.17).clamp(0, 1) * ((0.92 - fraction) / 0.17).clamp(0, 1)
    weight *= ((0.50 - mismatch) / 0.25).clamp(0, 1) * (pool((phases > 1.0001).float()) == 0)
    offsets = (estimated_mean - pool(sites)) * weight
    return torch.stack(
        [offsets[:, [i for i, color in enumerate(colors) if color == c]].mean(1) for c in range(3)],
        dim=1,
    )


@torch.inference_mode()
def correct_partial_clipping(rgb, raw, colors, shot, read, device):
    """Adjust a blended CPU CHW frame in place. Input extents include complete Bayer cells.

    Return the number of eight-pixel grid locations with a nonzero correction
    in any channel. Sample all model residuals before writing corrected pixels.
    """
    sigma = math.sqrt(shot + read)
    if sigma < 0.0005:
        return 0
    height, width = raw.shape
    if height % 2 or width % 2 or rgb.shape != (3, height, width):
        raise ValueError("Partial clipping requires aligned RGB and complete Bayer cells")
    colors = torch.as_tensor(colors).tolist()
    if sorted(colors) != [0, 1, 1, 2]:
        raise ValueError("Partial clipping requires a Bayer pattern")
    shape = ((height + 7) // 8, (width + 7) // 8)
    grid = torch.zeros((1, 3, *shape), dtype=torch.float32)
    block = BLOCK_SIZE
    samples = raw.numpy()
    active = 0
    for y in range(0, height, block):
        for x in range(0, width, block):
            end_y, end_x = min(y + block, height), min(x + block, width)
            top, left = max(0, y - 8), max(0, x - 8)
            bottom, right = min(height, end_y + 8), min(width, end_x + 8)
            if samples[top:bottom, left:right].max() < 1 - 1e-6:
                continue
            # Only windows containing a clipped site can contribute. Restrict
            # the model upload to those windows and their measurement halo.
            clipped = samples[top:bottom, left:right] >= 1 - 1e-6
            ys = np.flatnonzero(clipped.any(axis=1)) + top
            xs = np.flatnonzero(clipped.any(axis=0)) + left
            first_y = max(y, (int(ys[0]) - 4) // 8 * 8)
            first_x = max(x, (int(xs[0]) - 4) // 8 * 8)
            end_y = min(end_y, ((int(ys[-1]) + 4) // 8 + 1) * 8)
            end_x = min(end_x, ((int(xs[-1]) + 4) // 8 + 1) * 8)
            if first_y >= end_y or first_x >= end_x:
                continue
            top, left = max(0, first_y - 8), max(0, first_x - 8)
            bottom, right = min(height, end_y + 8), min(width, end_x + 8)
            cells = _offset_grid(
                rgb[:, top:bottom, left:right].to(device),
                raw[top:bottom, left:right].to(device),
                colors,
                sigma,
            )
            dest = grid[:, :, first_y // 8 : (end_y + 7) // 8, first_x // 8 : (end_x + 7) // 8]
            dy, dx = (first_y - top) // 8, (first_x - left) // 8
            dest.copy_(cells[:, :, dy : dy + dest.shape[2], dx : dx + dest.shape[3]])
            active += torch.count_nonzero(dest.any(dim=1)).item()
    if active:
        # Interpolate on the global grid with one coarse neighbour across
        # block boundaries. Interior blocks never see a replicated tile edge.
        for y in range(0, height, block):
            for x in range(0, width, block):
                end_y, end_x = min(y + block, height), min(x + block, width)
                gy, gx = max(0, y // 8 - 1), max(0, x // 8 - 1)
                patch = grid[:, :, gy : (end_y + 7) // 8 + 1, gx : (end_x + 7) // 8 + 1]
                if patch.any():
                    corr = F.interpolate(
                        patch.to(device), scale_factor=8, mode="bilinear", align_corners=False
                    )[0]
                    yy, xx = y - gy * 8, x - gx * 8
                    rgb[:, y:end_y, x:end_x].add_(
                        corr[:, yy : yy + end_y - y, xx : xx + end_x - x].cpu()
                    )
    return active
