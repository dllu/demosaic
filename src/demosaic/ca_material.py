"""Bounded two-material reconstruction at junctions and on coherent painted surfaces."""

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    label,
    maximum_filter,
    minimum_filter,
)


def _flat_colors(guide, lum, noise):
    # Pool compact, connected, low-gradient material interiors. A star-shaped
    # highlight and the face of a painted letter can each supply ONE spectrum
    # for its rim. Larger or textured surfaces retain their local estimates.
    local_range = maximum_filter(lum, 5) - minimum_filter(lum, 5)
    wide_range = maximum_filter(lum, 17) - minimum_filter(lum, 17)
    flat = local_range < (2 * noise + 0.085 * wide_range)
    labels, _ = label(flat)
    colors = guide.copy()
    pooled = np.zeros_like(labels)
    surrounds = np.zeros((labels.max() + 1, 3))
    supported = np.zeros(labels.max() + 1, dtype=bool)
    for i, sl in enumerate(find_objects(labels), 1):
        if not sl or max(s.stop - s.start for s in sl) > 48:
            continue
        # Partial interiors at the work-window edge may belong to a larger object.
        if any(s.start == 0 or s.stop == n for s, n in zip(sl, lum.shape)):
            continue
        m = labels[sl] == i
        if m.sum() < 8:
            continue
        values = guide[:, sl[0], sl[1]][:, m]
        center = np.median(values, axis=1)
        span = np.quantile(values, 0.9, axis=1) - np.quantile(values, 0.1, axis=1)
        contrast = float(np.max(wide_range[sl][m]))
        if span.max() < 0.13 * contrast + 3 * np.median(noise[sl][m]):
            colors[:, sl[0], sl[1]][:, m] = center[:, None]
            pooled[sl][m] = i
            # Sample the adjacent, darker material once per resolved interior.
            # Keep this estimate only when both modes contain a consistent
            # spectrum. This anchors the shadow side of a small isolated contour.
            ring = tuple(
                slice(max(0, s.start - 13), min(n, s.stop + 13)) for s, n in zip(sl, lum.shape)
            )
            field = lum[ring]
            eligible = flat[ring] & (field < np.median(lum[sl][m]) - 0.45 * contrast)
            if eligible.sum() >= 20:
                values = guide[:, ring[0], ring[1]][:, eligible]
                quant = np.quantile(values, [0.15, 0.5, 0.85], axis=1)
                if np.max(quant[2] - quant[0]) < 0.045 * contrast + 2 * np.median(
                    noise[ring][eligible]
                ):
                    # Verify that a sharp material boundary, blurred back to
                    # the guide's resolution, explains the surrounding data.
                    # Shaded bulbs and leaves can supply two color modes while
                    # having a continuous gradient between those modes.
                    box = tuple(
                        slice(max(0, s.start - 7), min(n, s.stop + 7))
                        for s, n in zip(sl, lum.shape)
                    )
                    delta = center - quant[1]
                    region = guide[:, box[0], box[1]] - quant[1][:, None, None]
                    amplitude = np.linalg.norm(delta)
                    if amplitude < 24 * np.median(noise[box]) or center.max() >= 0.94:
                        continue
                    fraction = np.einsum("chw,c->hw", region, delta) / amplitude**2
                    blurred = gaussian_filter((fraction > 0.5).astype("f"), 1.45)
                    optical_error = region - blurred * delta[:, None, None]
                    if np.sqrt(np.mean((optical_error**2).sum(0))) < 0.095 * amplitude:
                        surrounds[i] = quant[1]
                        supported[i] = True
    return colors, local_range, pooled, surrounds, supported


def _material_pair(
    guide, anchors, flat_range, pooled, surrounds, supported, luminance, iy, ix, noise
):
    # Separate two photometric modes. Samples between them remain available to
    # verify the color line, but are poor measurements of either material.
    ky, kx = np.mgrid[-12:13:2, -12:13:2]
    yy = (iy[:, None] + ky.ravel()).clip(0, luminance.shape[0] - 1)
    xx = (ix[:, None] + kx.ravel()).clip(0, luminance.shape[1] - 1)
    samples = guide[:, yy, xx].transpose(1, 2, 0)
    lum = luminance[yy, xx]
    ordered = np.sort(lum, axis=1)
    lo = ordered[:, 8:16].mean(1, keepdims=True)
    hi = ordered[:, -16:-8].mean(1, keepdims=True)
    spread = (hi - lo).clip(1e-7)
    bandwidth = 0.055 * spread + noise[:, None]
    # A narrow wire or a ridge has no independently observed flat interior.
    # Such features are reconstructed by the CFA network and Quality prior.
    flat = np.clip(
        (0.22 * spread + 2 * noise[:, None] - flat_range[yy, xx]) / (0.12 * spread), 0, 1
    )
    anchor_colors = anchors[:, yy, xx].transpose(1, 2, 0)
    spatial = np.exp(-(kx.ravel() ** 2 + ky.ravel() ** 2) / (2 * 8.0**2))

    def material(center):
        weights = np.exp(-0.5 * ((lum - center) / bandwidth) ** 2)
        count = weights.mean(1)
        core = weights * flat
        weights = core * spatial
        total = weights.sum(1).clip(1e-9)
        estimate = (anchor_colors * weights[:, :, None]).sum(1) / total[:, None]
        # If a single resolved material interior supplies most of this endpoint,
        # share its spectrum all along its contour. This suppresses alternating
        # light/dark shoulders due solely to changing the local sampling stencil.
        labels = pooled[yy, xx]
        best = (weights * (labels != 0)).argmax(1)
        k = np.arange(len(estimate))
        dominant = labels[k, best]
        fraction = (weights * (labels == dominant[:, None])).sum(1) / total
        use = (dominant != 0) * np.clip((fraction - 0.3) / 0.3, 0, 1)
        estimate += use[:, None] * (anchor_colors[k, best] - estimate)
        return estimate, count, core.mean(1), dominant, use

    a, fa, ca, _, _ = material(lo)
    b, fb, cb, bright_id, dominance = material(hi)
    surrounding = surrounds[bright_id]
    agreement = np.max(abs(surrounding - a) / (abs(b - a) + noise[:, None] + 1e-7), axis=1)
    pair = supported[bright_id] * dominance * np.clip((0.11 - agreement) / 0.06, 0, 1)
    a += pair[:, None] * (surrounding - a)
    mass = np.minimum(fa, fb)
    # Test that intermediate colors can actually be explained by those two spectra.
    q = ((lum - lo) / spread).clip(0, 1)
    residual = samples - (a[:, None, :] + q[:, :, None] * (b - a)[:, None, :])
    rms = np.sqrt(np.mean(residual**2, axis=1))
    rel = (rms / (abs(b - a) + 4 * noise[:, None] + 1e-8)).max(1)
    confidence = np.clip((mass - 0.035) / 0.065, 0, 1) * np.clip((fa + fb - 0.29) / 0.20, 0, 1)
    confidence *= np.clip((np.minimum(ca, cb) - 0.018) / 0.035, 0, 1)
    confidence *= np.clip((0.16 - rel) / 0.08, 0, 1)
    confidence = np.maximum(confidence, pair * np.clip((0.15 - rel) / 0.075, 0, 1))
    confidence *= np.clip((spread[:, 0] / noise.clip(1e-6) - 9) / 9, 0, 1)
    return a, b, confidence


def _coverage(raw, px, py, phases, profile, dark, bright, shot, read):
    """Fit local fractional coverage and its two derivatives to CFA sites.

    Detector samples can have different spectra, variances and subpixel positions.
    Solve the three normal equations on the green grid before inverting the optical
    transition. Independent spectra permit actual chromatic edges.
    """
    ky, kx = np.mgrid[-1:2, -1:2] * 2
    normal = np.zeros((len(px), 3, 3))
    rhs = np.zeros((len(px), 3))
    delta = bright - dark
    for phase, c in enumerate(phases):
        dx, dy = profile.offset(px, py, raw.shape, c)
        ox, oy = phase % 2, phase // 2
        xx = (2 * np.rint((px + dx - ox) / 2).astype(int) + ox)[:, None] + kx.ravel()
        yy = (2 * np.rint((py + dy - oy) / 2).astype(int) + oy)[:, None] + ky.ravel()
        xx = xx.clip(ox, raw.shape[1] - 1 - (raw.shape[1] - 1 - ox) % 2)
        yy = yy.clip(oy, raw.shape[0] - 1 - (raw.shape[0] - 1 - oy) % 2)
        ix, iy = profile.offset(xx, yy, raw.shape, c, inverse=True)
        u, v = xx + ix - px[:, None], yy + iy - py[:, None]
        values = raw[yy, xx]
        # Use the variance at half coverage to avoid moving the fitted boundary
        # towards the darker side of a high-contrast Poisson observation.
        var = read + shot * np.maximum(0, (dark[:, c] + bright[:, c]) * 0.5) + 1e-9
        weight = np.exp(-0.5 * (u * u + v * v) / 0.85**2) / var[:, None]
        basis = np.stack((np.ones_like(u), u, v), axis=-1) * delta[:, None, c, None]
        normal += basis.transpose(0, 2, 1) @ (basis * weight[:, :, None])
        rhs += (basis * (weight * (values - dark[:, None, c]))[:, :, None]).sum(1)
    reg = 1e-7 * normal[:, 0, 0] + 1e-8
    normal[:, range(3), range(3)] += reg[:, None]
    coeff = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
    # Approximate the subpixel 50% contour from the raw fit. Reintegrate the
    # locally planar boundary over a half-width sampling aperture.
    slope = np.abs(coeff[:, 1:]).sum(1)
    return np.clip(0.5 + (coeff[:, 0] - 0.5) / (0.38 * slope).clip(0.04), 0, 1)


def restore_materials(result, guide, lum, raw, profile, phases, roi, origin, shot, read):
    x, y, w, h = roi
    l, t = origin
    sl = np.s_[y - t : y - t + h, x - l : x - l + w]
    contrast = maximum_filter(lum, 15) - minimum_filter(lum, 15)
    noise = np.sqrt(read + shot * lum.clip(0) + 1e-10)
    anchors, flat_range, pooled, surrounds, supported = _flat_colors(guide, lum, noise)
    seeds = supported[pooled]
    if seeds.any():
        distance, nearest = distance_transform_edt(~seeds, return_indices=True)
        near_shape = np.clip((20 - distance) / 4, 0, 1)
    else:
        near_shape = np.zeros_like(lum)

    # An extended edge can lack a compact interior. Require two resolved
    # plateaus, a common orientation and a narrow blurred step, then use
    # the fit only on the boundary itself. This leaves shading intact.
    gy, gx = np.gradient(gaussian_filter(lum, 1.0))
    xx2, xy, yy2 = (gaussian_filter(v, 4) for v in (gx * gx, gx * gy, gy * gy))
    coherence = np.hypot(xx2 - yy2, 2 * xy) / (xx2 + yy2 + 1e-12)
    steepness = np.hypot(gy, gx) / (contrast + 1e-8)
    straight = np.clip((coherence - 0.93) / 0.06, 0, 1)
    straight *= np.clip((steepness - 0.055) / 0.08, 0, 1)
    straight *= np.clip((contrast / noise - 22) / 18, 0, 1)
    straight *= maximum_filter(guide.max(axis=0), 15) < 0.94
    evidence = np.maximum(near_shape[sl], straight[sl])
    yy, xx = np.nonzero((contrast[sl] > 9 * noise[sl]) & (evidence > 0))
    for start in range(0, len(xx), 512):
        cx, cy = xx[start : start + 512], yy[start : start + 512]
        iy, ix = cy + y - t, cx + x - l
        a, b, conf = _material_pair(
            guide, anchors, flat_range, pooled, surrounds, supported, lum, iy, ix, noise[iy, ix]
        )
        conf *= evidence[cy, cx]
        good = conf > 0.001
        if not good.any():
            continue
        cx, cy, a, b, conf = cx[good], cy[good], a[good], b[good], conf[good]
        alpha = _coverage(raw, cx + x, cy + y, phases, profile, a, b, shot, read)
        proposed = a + alpha[:, None] * (b - a)
        current = result[:, cy, cx].T
        result[:, cy, cx] = (current + conf[:, None] * (proposed - current)).T

    # Continue the measured exterior level into statistically compatible shadow
    # pixels beside small, resolved shapes. This prevents a narrow shoulder
    # where the raw edge solution rejoins the denoised background.
    if seeds.any():
        sy, sx = (v[sl] for v in nearest)
        bg = surrounds[pooled[sy, sx]].transpose(2, 0, 1)
        span = abs(anchors[:, sy, sx] - bg)
        uncertainty = noise[sl] + 1e-8
        for plateau in (bg, anchors[:, sy, sx]):
            prior_error = (
                abs(guide[:, sl[0], sl[1]] - plateau) / (0.04 * span + 3 * uncertainty)
            ).max(0)
            observed_error = (abs(result - plateau) / (0.035 * span + 3 * uncertainty)).max(0)
            support = np.clip((20 - distance[sl]) / 4, 0, 1) * np.clip(2 - prior_error, 0, 1)
            support *= np.clip(2 - observed_error, 0, 1)
            result += support * (plateau - result)
