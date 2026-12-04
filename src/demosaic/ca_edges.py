"""Joint CFA reconstruction using radial lens geometry, a learned inverse and material fits."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from .formats import bayer_phases
from .inference import restore_tiled, validate_sensor_roi


def expand(roi, border, shape):
    x, y, w, h = roi
    l, t = max(0, x - border), max(0, y - border)
    return l, t, min(shape[1], x + w + border) - l, min(shape[0], y + h + border) - t


def geometric(prior, origin, roi, shape, profile):
    x, y, w, h = roi
    yy, xx = np.mgrid[y : y + h, x : x + w]
    channels = []
    for c in range(3):
        dx, dy = profile.offset(xx, yy, shape, c)
        if not np.any(dx) and not np.any(dy):
            channels.append(
                prior[c, y - origin[1] : y - origin[1] + h, x - origin[0] : x - origin[0] + w]
            )
        else:
            sx, sy = xx - origin[0] + dx, yy - origin[1] + dy
            # Cubic spline prefilter has a decaying tail. Bound the temporary even
            # for a full-frame parent; sixteen guard samples suffice at float32.
            left = max(0, int(np.floor(sx.min())) - 16)
            top = max(0, int(np.floor(sy.min())) - 16)
            patch = prior[c, top : int(np.ceil(sy.max())) + 17, left : int(np.ceil(sx.max())) + 17]
            channels.append(map_coordinates(patch, (sy - top, sx - left), order=3, mode="nearest"))
    return np.stack(channels)


def reconstruct_region(raw, prior, origin, roi, pattern, wb, profile, shot, read, component=None):
    """Process in bounded overlapping blocks; neighbor queries use the full sensor grid."""
    phases = np.array(bayer_phases(pattern))
    x0, y0, width, height = roi
    out = np.empty((3, height, width), dtype="f")
    for y in range(y0, y0 + height, 384):
        for x in range(x0, x0 + width, 384):
            w, h = min(384, x0 + width - x), min(384, y0 + height - y)
            yy, xx = np.mgrid[y : y + h, x : x + w]
            red = profile.offset(xx, yy, raw.shape, 0)
            blue = profile.offset(xx, yy, raw.shape, 2)
            separation = np.maximum.reduce(
                (np.hypot(*red), np.hypot(*blue), np.hypot(red[0] - blue[0], red[1] - blue[1]))
            )
            blend = np.clip((separation - 0.08) / 0.28, 0, 1)
            if not blend.any():
                out[:, y - y0 : y - y0 + h, x - x0 : x - x0 + w] = geometric(
                    prior, origin, (x, y, w, h), raw.shape, profile
                )
                continue
            l, t, sw, sh = expand((x, y, w, h), 76, raw.shape)
            # Only interpolate a local source rectangle, including cubic filter support.
            gx, gy, gw, gh = expand((l, t, sw, sh), profile.halo(raw.shape), raw.shape)
            ix, iy = max(0, gx - origin[0]), max(0, gy - origin[1])
            local = prior[:, iy : gy + gh - origin[1], ix : gx + gw - origin[0]]
            aligned = geometric(
                local, (origin[0] + ix, origin[1] + iy), (l, t, sw, sh), raw.shape, profile
            )
            lum = np.einsum(
                "chw,c->hw", aligned, np.asarray(wb, dtype="f") * [0.2, 0.6, 0.2]
            ).astype("f")
            nx = gaussian_filter(lum, 0.95, order=(0, 1))
            ny = gaussian_filter(lum, 0.95, order=(1, 0))
            length = np.hypot(nx, ny)
            sl = np.s_[y - t : y - t + h, x - l : x - l + w]
            result = aligned[:, sl[0], sl[1]].copy()
            if component is not None:
                from .ca_component import predict_region

                learned = predict_region(
                    component, raw, profile, (l, t, sw, sh), pattern, wb, shot, read
                )
                # The component learns high-frequency reconstruction. Anchor local
                # exposure and coarse color to Quality, preserving absolute radiometry.
                d = learned - aligned
                noise_lum = np.sqrt(read + shot * lum.clip(0) + 1e-9)
                detail_weight = np.clip((length / noise_lum - 1.0) / 3, 0, 1)
                result += ((d - gaussian_filter(d, (0, 2.5, 2.5))) * detail_weight)[:, sl[0], sl[1]]
            from .ca_material import restore_materials

            restore_materials(
                result, aligned, lum, raw, profile, phases, (x, y, w, h), (l, t), shot, read
            )
            baseline = aligned[:, sl[0], sl[1]]
            out[:, y - y0 : y - y0 + h, x - x0 : x - x0 + w] = baseline + blend * (
                result - baseline
            )
    return torch.from_numpy(out)


def restore_joint_ca(
    model,
    raw,
    colors,
    *,
    profile,
    wb,
    roi=None,
    component=None,
    calibrate_residual=True,
    prior_grid_shift=0,
    **options,
):
    shape = raw.shape
    roi = validate_sensor_roi(roi, shape) if roi is not None else (0, 0, shape[1], shape[0])
    pattern = "".join("RGB"[c] for c in colors.tolist())
    calibrated = profile
    calibration = None
    if calibrate_residual:
        profile, calibration = refine_profile(
            np.asarray(raw), pattern, profile, options["shot"], options["read"]
        )
    parent = expand(roi, profile.halo(shape) + 76, shape)
    if prior_grid_shift % 2 or not 0 <= prior_grid_shift <= parent[0]:
        raise ValueError("Prior grid shift must preserve CFA phase and context")
    prior_roi = (parent[0] - prior_grid_shift, *parent[1:])
    prior, stats = restore_tiled(
        model, raw[:, prior_grid_shift:], colors, wb=wb, roi=prior_roi, **options
    )
    result = reconstruct_region(
        np.asarray(raw),
        prior.numpy(),
        parent[:2],
        roi,
        pattern,
        wb,
        profile,
        options["shot"],
        options["read"],
        component,
    )
    stats["joint_ca"] = {
        "method": "calibrated-bayer-edge-fit",
        "sensor_xywh": list(roi),
        "prior_sensor_xywh": list(parent),
        "profile": vars(profile),
        "embedded_profile": vars(calibrated),
        "residual_fit": calibration,
    }
    return result, stats


def refine_profile(raw, pattern, profile, shot, read):
    """Estimate a smooth radial residual from independent full-frame CFA patches.

    Fit high-pass structure along the radius after applying the embedded calibration.
    Reject low-SNR or poorly correlated patches and robustly pool the remaining
    shifts. The same fitted curve is used for every tile and ROI of the exposure.
    """
    from .lateral_ca import RadialCA

    h, w = raw.shape
    phases = np.array(bayer_phases(pattern)).reshape(2, 2)
    size = min(144, min(h, w) // 4 * 2)
    if size < 48:
        return profile, {"counts": [0, 0]}
    gy, gx = np.mgrid[:size, :size]
    masks = phases[gy % 2, gx % 2]
    den = [gaussian_filter((masks == c).astype("f"), 1.25) for c in range(3)]
    step = np.hypot(w, h) / 2
    rows_y = np.unique(np.linspace(0, h - size, 20).astype(int) // 2 * 2)
    columns = np.unique(np.linspace(0, w - size, 26).astype(int) // 2 * 2)

    def fit_row(y):
        row_fits = [[], []]
        for x in columns:
            region = raw[y : y + size, x : x + size]
            pos = np.array([x + size / 2 - w / 2, y + size / 2 - h / 2])
            dist = np.linalg.norm(pos)
            if dist < 0.12 * step or np.mean(region > 0.96) > 0.1:
                continue
            direction = pos / dist
            channels = []
            for c in range(3):
                plane = gaussian_filter(region * (masks == c), 1.25) / den[c]
                channels.append(plane - gaussian_filter(plane, 3))
            cut = np.s_[12:-12:2, 12:-12:2]
            ref = channels[1][cut]
            if np.mean(ref**2) < max(1e-10, 0.5 * (shot * max(0, float(region.mean())) + read)):
                continue
            for c, rows in zip((0, 2), row_fits):
                dx, dy = profile.offset(x + gx[cut], y + gy[cut], raw.shape, c)
                xx, yy = gx[cut] + dx, gy[cut] + dy
                a = channels[c]

                offsets = np.linspace(-2.0, 2.0, 9)
                scores = np.empty(len(offsets))
                for i, offset in enumerate(offsets):
                    v = map_coordinates(
                        a, (yy + offset * direction[1], xx + offset * direction[0]), order=1
                    )
                    scores[i] = (ref * v).sum() / max(
                        1e-12, np.linalg.norm(ref) * np.linalg.norm(v)
                    )
                k = scores.argmax()
                if 0 < k < len(scores) - 1 and scores[k] > 0.88:
                    curvature = 2 * scores[k] - scores[k - 1] - scores[k + 1]
                    if curvature > 0.002:
                        peak = offsets[k] + 0.25 * (scores[k + 1] - scores[k - 1]) / curvature
                        rows.append((dist / step, peak, curvature * (scores[k] - 0.87)))
        return row_fits

    fits = [[], []]
    # Patches are independent. Ordered collection preserves the original
    # floating-point order in the robust radial least-squares fit below.
    with ThreadPoolExecutor(max_workers=min(4, len(rows_y))) as pool:
        for row_fits in pool.map(fit_row, rows_y):
            for values, observations in zip(fits, row_fits):
                values.extend(observations)
    knots = np.unique(np.r_[profile.radii, np.linspace(0, 1, 13)])
    tables = []
    details = {"counts": [len(rows) for rows in fits], "radial_residual_px": []}
    for table, rows in zip((profile.red, profile.blue), fits):
        coeff = np.zeros(2)
        if len(rows) >= 8:
            r, s, evidence = np.asarray(rows).T
            design = np.column_stack((r, r**3))
            evidence = evidence / np.median(evidence)
            weight = evidence.copy()
            for _ in range(5):
                a = design.T * weight
                coeff = np.linalg.solve(a @ design + np.eye(2) * 0.1, a @ s)
                error = s - design @ coeff
                weight = evidence * np.minimum(1, 0.15 / np.abs(error).clip(1e-9))
        details["radial_residual_px"].append(coeff.tolist())
        tables.append(
            tuple(
                np.interp(knots, profile.radii, table)
                + np.clip(coeff[0] + coeff[1] * knots**2, -3, 3) / step
            )
        )
    return RadialCA(tuple(knots), *tables), details
