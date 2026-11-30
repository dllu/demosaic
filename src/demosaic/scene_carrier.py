"""Sub-noise periodic detail inferred from an exterior Bayer field and local green sites."""

from functools import lru_cache

import numpy as np
from scipy.fft import rfft2
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import expit

FIELD = 512
CELL = 160


@lru_cache(maxsize=1)
def _geometry():
    half = FIELD // 2
    fy = np.fft.fftfreq(FIELD, d=2)[:, None]
    fx = np.fft.rfftfreq(FIELD, d=2)
    radius = np.hypot(fx, fy)
    band = (radius > 0.077) & (radius < 0.195) & (abs(fy) > 0.26 * fx) & (abs(fy) < 3.8 * fx)
    window = np.hanning(half)
    yy, xx = np.mgrid[:half, :half].astype(np.float32) * 2
    return np.outer(window, window).astype(np.float32), yy, xx, band & (fy > 0), band & (fy < 0)


def _offset(a, center, b):
    left, mid, right = np.log(np.maximum([a, center, b], 1e-16))
    return 0.5 * np.clip((left - right) / min(left + right - 2 * mid, -1e-9), -1.0, 1.0)


def _frequencies(green, highpass, mask, sectors, shot, read):
    power = abs(rfft2(highpass.mean(0) * mask, s=(FIELD, FIELD))) ** 2
    # Reject peaks consistent with sensor noise or broad photographic texture.
    variance = (
        max(float((green.mean(0) * mask**2).sum()) * shot + read * (mask**2).sum(), 1e-9) * 0.5
    )
    noise = max(variance, np.median(power[sectors[0] | sectors[1]]) / np.log(2))
    result = []
    for band in sectors:
        iy, ix = np.unravel_index(np.where(band, power, -1).argmax(), power.shape)
        center = power[iy, ix]
        if center < 18 * noise:
            return []
        dx = _offset(power[iy, ix - 1], center, power[iy, ix + 1])
        dy = _offset(power[iy - 1, ix], center, power[iy + 1, ix])
        result.append(
            ((ix + dx) / (2 * FIELD), ((iy if iy < FIELD // 2 else iy - FIELD) + dy) / (2 * FIELD))
        )
    return result


def refine_scene_carriers(parent, raw, colors, x, y, shot, read, wb, matrix, *, short_guard=False):
    """Refine a 160px RGB cell only when two exterior waves recur around the query.

    The 512px field excludes the cell and a 20px halo when nominating frequency,
    phase and amplitude. Both green lattices then measure local signed contrast.
    """
    if min(raw.shape[1:]) * 2 < FIELD:
        return parent, False
    inset = (FIELD - CELL) // 2
    left = min(max(x - inset, 0), 2 * raw.shape[2] - FIELD)
    top = min(max(y - inset, 0), 2 * raw.shape[1] - FIELD)
    planes = np.flatnonzero(np.asarray(colors) == 1)
    green = raw[planes, top // 2 : (top + FIELD) // 2, left // 2 : (left + FIELD) // 2]
    taper, yy, xx, plus, minus = _geometry()
    rx, ry = x - left, y - top
    mask = taper * (
        (xx < rx - 20) | (xx >= rx + CELL + 20) | (yy < ry - 20) | (yy >= ry + CELL + 20)
    )
    if mask.sum() < 1000:
        return parent, False
    highpass = green - gaussian_filter(green, 2.5, axes=(-2, -1), truncate=3)
    freqs = _frequencies(green, highpass, mask, (plus, minus), shot, read)
    if not freqs:
        return parent, False

    ys, xs = np.mgrid[:CELL, :CELL].astype(np.float32)
    quadrant = 2 * (yy >= ry + CELL // 2).astype(int) + (xx >= rx + CELL // 2)
    variance = np.maximum(0, gaussian_filter(parent[1], 16)) * shot + read
    parent_band = parent[1] - gaussian_filter(parent[1], 5, truncate=3)
    residual = np.zeros((CELL, CELL), dtype=np.float32)
    for fx, fy in freqs:
        angle = 2 * np.pi * (fx * xx + fy * yy)
        phase = np.exp(-1j * angle).astype(np.complex64)
        coeff = (
            sum(
                highpass[i] * phase * np.exp(-2j * np.pi * (fx * (p % 2) + fy * (p // 2)))
                for i, p in enumerate(planes)
            )
            * mask
        )
        votes = np.array([coeff[quadrant == i].sum() for i in range(4)])
        total = votes.sum()
        amplitude = abs(total)
        scores = (votes * total.conjugate()).real / max(amplitude, 1e-12)
        if (
            amplitude < 0.85 * abs(votes).sum()
            or scores.min() < 0.04 * amplitude
            or np.count_nonzero(scores > 0.12 * amplitude) < 3
        ):
            return parent, False

        transfer = 1 - np.exp(-2 * np.pi**2 * 2.5**2 * 4 * (fx**2 + fy**2))
        amplitude /= mask.sum() * transfer
        if amplitude > 0.40 * np.sqrt(np.median(variance)):
            return parent, False
        phi = np.angle(total)
        template = np.cos(2 * np.pi * (fx * (xs + rx) + fy * (ys + ry)) + phi)
        existing = 2 * gaussian_filter(parent_band * template, 16, truncate=3) / transfer
        measured = np.zeros_like(existing)
        support = []
        short = []
        for i, p in enumerate(planes):
            offset = 2 * np.pi * (fx * (p % 2) + fy * (p // 2))
            signed = highpass[i] * np.cos(angle + offset + phi)
            # Interpolate each green estimate at its own native CFA offset.
            coords = [(ys + ry - p // 2) / 2, (xs + rx - p % 2) / 2]
            if short_guard:
                near = gaussian_filter(signed, 3, truncate=3)
                short.append(2 * map_coordinates(near, coords, order=1, mode="nearest") / transfer)
            for sigma in (5, 8):
                filtered = gaussian_filter(signed, sigma, truncate=3)
                sample = map_coordinates(filtered, coords, order=1, mode="nearest") / transfer
                if sigma == 5:
                    support.append(2 * sample)
                else:
                    measured += sample
        # A two-hypothesis likelihood for zero versus exterior amplitude,
        # followed by a shorter, separate check on each physical green lattice.
        local_var = np.maximum(variance, 1e-12) / (4 * np.pi * 8**2)
        prob = expit(np.clip((measured * amplitude - 0.5 * amplitude**2) / local_var, -30, 30))
        target = prob * (0.6 * amplitude + 0.4 * np.clip(measured, 0, 1.5 * amplitude))
        z = np.minimum(*support) / np.sqrt(np.maximum(variance, 1e-12) / (2 * np.pi * 5**2))
        weight = np.clip((z + 0.25) / 1.75, 0, 1) * prob
        if short_guard:
            # A six-sensor-pixel scale reduces transfer across interruptions in a real wire.
            stderr = np.sqrt(np.maximum(variance, 1e-12) / (4 * np.pi * 3**2))
            near_z = (short[0] + short[1]) / (2 * stderr)
            weight *= np.clip((near_z + 0.5) / 2, 0, 1)
        residual += weight * np.clip(target - existing, 0, amplitude) * template

    edge = np.clip(np.minimum(np.arange(CELL) + 0.5, CELL - 0.5 - np.arange(CELL)) / 12, 0, 1)
    try:
        neutral = np.linalg.solve(matrix, np.ones(3)) / wb
    except np.linalg.LinAlgError:
        return parent, False
    if not np.isfinite(neutral).all() or abs(neutral[1]) < 1e-8:
        return parent, False
    delta = 0.8 * residual * edge[:, None] * edge[None, :] * (neutral / neutral[1])[:, None, None]
    return parent + delta.astype(parent.dtype), True
