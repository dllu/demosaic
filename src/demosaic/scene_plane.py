"""Estimate smooth camera RGB fields from multiscale, noise-checked Bayer planes."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from .cfa import PATTERNS

PLANE_SIZES = (256, 512, 1024)


@lru_cache(maxsize=8)
def _plane_coordinates(n):
    k = n // 4
    yy, xx = np.mgrid[:k, :k]
    x = (xx + 0.5) * 4 - n / 2
    y = (yy + 0.5) * 4 - n / 2
    return x, y, np.mean(x * x), np.mean(y * y)


@lru_cache(maxsize=8)
def _taper(n):
    return np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2


def _fit_window(raw, colors, shot, read):
    """Fit an affine field at the physical center of every same-phase block."""
    n = raw.shape[-1]
    block = 4
    k = n // block
    x, y, x_power, y_power = _plane_coordinates(n)
    samples = raw.reshape(4, k, block, k, block).mean((2, 4), dtype=np.float64)
    center = samples.mean((1, 2))
    dx = (samples * x).mean((1, 2)) / x_power
    dy = (samples * y).mean((1, 2)) / y_power
    fitted = center[:, None, None] + dx[:, None, None] * x + dy[:, None, None] * y
    var = (shot * fitted.clip(min=0) + read + 1e-12) / (block * block)
    if fitted.min() < 0 or fitted.max() > 0.9:
        return None
    residual = samples - fitted
    # Reduced chi-square detects widespread low contrast. Coarser groups and
    # peak residuals veto small objects and departures from the fitted plane.
    for group in (1, 2, 4):
        size = k // group
        shape = (4, size, group, size, group)
        z2 = residual.reshape(shape).sum((2, 4)) ** 2 / var.reshape(shape).sum((2, 4))
        dof = size * size - 3
        if np.any(z2.sum((1, 2)) > dof + 5 * np.sqrt(2 * dof)) or z2.max() > 30:
            return None
    # Packed coordinates above use cell centers. Map each coefficient back to
    # native pixel centers before averaging the two spatially offset greens.
    phase = np.arange(4)
    offsets = center - dx * (phase % 2 - 0.5) / 2 - dy * (phase // 2 - 0.5) / 2
    coeff = np.stack((offsets, dx / 2, dy / 2), axis=1)
    return np.stack([coeff[np.asarray(colors) == c].mean(0) for c in range(3)])


def _origins(start, end, n, width):
    """Full-sensor anchored, half-overlapping windows intersecting the query."""
    stride = n // 2
    return range(max(0, (start - n) // stride + 1) * stride, min(end, width - n + 1), stride)


def refine_smooth_region(parent, packed, colors, roi, *, shot, read, sizes=PLANE_SIZES, _fit=None):
    """Apply validated planes to camera-linear RGB inside a sensor ROI.

    Supply a five-native-pixel halo (or more) around the ROI in the parent for
    exact high-band preservation, by passing a larger ROI and cropping later.
    Packed RAW contains the entire even-sized sensor field or scene canvas.
    """
    x, y, w, h = roi
    if parent.shape != (3, h, w) or packed.ndim != 3 or packed.shape[0] != 4:
        raise ValueError("Expected co-registered camera RGB and packed Bayer phases")
    if (
        min(x, y) < 0
        or min(w, h) <= 0
        or x + w > 2 * packed.shape[2]
        or y + h > 2 * packed.shape[1]
    ):
        raise ValueError("ROI must lie inside the packed RAW")
    if (
        tuple(colors) not in PATTERNS.values()
        or not np.isfinite((shot, read)).all()
        or min(shot, read) < 0
    ):
        raise ValueError("Invalid Bayer colors or noise coefficients")
    if shot + read == 0:
        return parent.copy(), {}
    low = None
    out = parent.copy()
    counts = {}
    for n in sizes:
        acc = weights = None
        taper = _taper(n)
        count = 0
        for top in _origins(y, y + h, n, 2 * packed.shape[1]):
            for left in _origins(x, x + w, n, 2 * packed.shape[2]):
                if _fit is None:
                    win = packed[:, top // 2 : (top + n) // 2, left // 2 : (left + n) // 2]
                    coeff = _fit_window(win, colors, shot, read)
                else:
                    coeff = _fit(left, top, n)
                if coeff is None:
                    continue
                if low is None:
                    low = gaussian_filter(parent, 1.6, axes=(-2, -1), mode="nearest", truncate=3)
                if acc is None:
                    acc = np.zeros_like(parent)
                    weights = np.zeros((h, w), dtype=np.float32)
                count += 1
                a, b = max(x, left), max(y, top)
                c, d = min(x + w, left + n), min(y + h, top + n)
                xx = np.arange(a - left, c - left)
                yy = np.arange(b - top, d - top)
                weight = taper[yy, None] * taper[xx]
                values = (
                    coeff[:, 0, None, None]
                    + coeff[:, 1, None, None] * (xx - (n - 1) / 2)
                    + coeff[:, 2, None, None] * (yy[:, None] - (n - 1) / 2)
                )
                sl = np.s_[b - y : d - y, a - x : c - x]
                weights[sl] += weight
                acc[:, sl[0], sl[1]] += values * weight
        # When all four overlapping fits agree the weights sum to one.
        # Missing support fades around a footprint, including scene boundaries.
        if acc is not None:
            out += acc - weights * (out - parent + low)
        counts[n] = count
    return out, counts


def _periodic_query(scene, colors, x, y, shot, read):
    """Cheap input-only screen before the four-donor Fourier fits."""
    from scipy.fft import rfft2

    indices = np.flatnonzero(np.asarray(colors) == 1)
    greens = scene[indices, y // 2 : y // 2 + 80, x // 2 : x // 2 + 80].mean(0)
    taper = np.hanning(80)
    window = np.outer(taper, taper)
    wave = rfft2((greens - (greens * window).sum() / window.sum()) * window)
    var = 0.5 * (shot * max(float(greens.mean()), 0) + read)
    power = abs(wave) ** 2 / (max(var, 1e-12) * np.square(window).sum())
    fy = np.fft.fftfreq(80, d=2)[:, None]
    fx = np.fft.rfftfreq(80, d=2)
    radius = np.hypot(fx, fy)
    band = (radius >= 0.077) & (radius <= 0.195) & (abs(fy) > 0.26 * fx) & (abs(fy) < 3.8 * fx)
    return min(power[band & (fy > 0)].max(), power[band & (fy < 0)].max()) >= 10


def detail_context(roi, shape):
    """Parent support for all sensor-anchored 160px cells touching this ROI."""
    h, w = shape
    x, y, rw, rh = roi
    a, b = max(0, x // 160 * 160 - 5), max(0, y // 160 * 160 - 5)
    c, d = min(w, ((x + rw + 159) // 160) * 160 + 5), min(h, ((y + rh + 159) // 160) * 160 + 5)
    return (a, b, c - a, d - b)


def restore_scene_detail(
    parent, packed, colors, extent, roi, *, shot, read, wb, matrix, screen_device=None
):
    """Return a native ROI from its co-registered RGB context and full RAW."""
    from .mesh_carrier_fit import refine_raw_mesh_carriers
    from .scene_carrier import refine_scene_carriers

    x, y, w, h = roi
    left, top, width, height = extent
    if parent.shape != (3, height, width) or not (
        left <= x and top <= y and x + w <= left + width and y + h <= top + height
    ):
        raise ValueError("RGB extent must include the requested sensor region")
    # Raw images with an incomplete final Bayer cell retain the neural edge.
    raw_h, raw_w = 2 * packed.shape[1], 2 * packed.shape[2]
    out = parent[:, y - top : y - top + h, x - left : x - left + w].copy()
    edge = np.minimum(1.0, np.minimum(np.arange(160) + 0.5, 159.5 - np.arange(160)) / 12).astype(
        np.float32
    )
    edge_taper = edge[:, None] * edge[None, :]
    cells = proposed = active = coherent_cells = 0
    if not shot + read:
        return out, {
            "mesh_cells": 0,
            "mesh_proposals": 0,
            "mesh_corrections": 0,
            "coherent_cells": 0,
        }

    rejected_planes, rejected_cells, mesh_proposals, rejected_mesh = set(), set(), None, set()
    if screen_device is not None:
        from .scene_screen import rejected_windows

        windows = {
            n: [
                (a, b)
                for b in _origins(
                    max(0, y // 160 * 160 - 5), min(raw_h, (y + h + 159) // 160 * 160 + 5), n, raw_h
                )
                for a in _origins(
                    max(0, x // 160 * 160 - 5), min(raw_w, (x + w + 159) // 160 * 160 + 5), n, raw_w
                )
            ]
            for n in PLANE_SIZES
        }
        full_cells = [
            (a, b)
            for b in range(y // 160 * 160, min(y + h, raw_h - 159), 160)
            for a in range(x // 160 * 160, min(x + w, raw_w - 159), 160)
        ]
        rejected_planes, rejected_cells, mesh_proposals, rejected_mesh = rejected_windows(
            packed, colors, full_cells, windows, shot, read, screen_device
        )

    @lru_cache(maxsize=8192)
    def fit(left, top, n):
        if (left, top, n) in rejected_planes:
            return None
        win = packed[:, top // 2 : (top + n) // 2, left // 2 : (left + n) // 2]
        return _fit_window(win, colors, shot, read)

    def render_row(by):
        cells = proposed = active = coherent_cells = 0
        for bx in range(x // 160 * 160, x + w, 160):
            a, b = bx, by
            c, d = min(raw_w, bx + 160), min(raw_h, by + 160)
            if a >= c or b >= d:
                continue
            # Include exactly the support of the parent high-pass kernel. The
            # Bayer plane tests themselves always see the full sensor field.
            l, t, r, s = max(0, a - 5), max(0, b - 5), min(raw_w, c + 5), min(raw_h, d + 5)
            if l < left or t < top or r > left + width or s > top + height:
                raise ValueError("Missing parent halo for scene-detail refinement")
            region = parent[:, t - top : s - top, l - left : r - left]
            smooth, _ = refine_smooth_region(
                region, packed, colors, (l, t, r - l, s - t), shot=shot, read=read, _fit=fit
            )
            smooth_tile = smooth[:, b - t : d - t, a - l : c - l]
            tile = smooth_tile
            cells += 1
            if c - a == d - b == 160:
                propose = (
                    (bx, by) in mesh_proposals
                    if mesh_proposals is not None
                    else _periodic_query(packed, colors, bx, by, shot, read)
                )
                proposed += int(propose)
                if propose and (bx, by) not in rejected_mesh:
                    tile = refine_raw_mesh_carriers(
                        smooth_tile,
                        packed,
                        colors,
                        (a, b, 160, 160),
                        shot=shot,
                        read=read,
                        white_balance=wb,
                        camera_to_srgb=matrix,
                    )
                coherent = False
                if (bx, by) not in rejected_cells:
                    tile, coherent = refine_scene_carriers(
                        tile, packed, colors, bx, by, shot, read, wb, matrix
                    )
                if coherent:
                    # The periodic exterior contradicts the smooth-field hypothesis.
                    original = parent[:, b - top : d - top, a - left : c - left]
                    tile = tile + edge_taper * (original - smooth_tile)
                    coherent_cells += 1
                active += int(tile is not smooth_tile and not np.array_equal(tile, smooth_tile))
            u, v = max(a, x), max(b, y)
            right, bottom = min(c, x + w), min(d, y + h)
            out[:, v - y : bottom - y, u - x : right - x] = tile[
                :, v - b : bottom - b, u - a : right - a
            ]
        return cells, proposed, active, coherent_cells

    rows = range(y // 160 * 160, y + h, 160)
    if screen_device is not None and len(rows) >= 8:
        # Each row owns disjoint output pixels. Fit candidates always read the original RAW.
        with ThreadPoolExecutor(max_workers=4) as pool:
            totals = list(pool.map(render_row, rows))
    else:
        totals = map(render_row, rows)
    cells, proposed, active, coherent_cells = (sum(col) for col in zip(*totals))
    return out, {
        "mesh_cells": cells,
        "mesh_proposals": proposed,
        "mesh_corrections": active,
        "coherent_cells": coherent_cells,
    }
