"""Experimental calibration from simultaneous color and green measurements on one exposure."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .formats import bayer_phases
from .lateral_ca import RadialCA


@dataclass(frozen=True)
class DecenteredCA(RadialCA):
    """A radial lens field plus translation and a bounded residual displacement spline."""

    knots: tuple
    residuals: tuple
    translations: tuple

    def offset(self, x, y, shape, channel, *, inverse=False):
        if channel == 1:
            return np.zeros_like(x), np.zeros_like(y)
        if inverse:
            px, py = x, y
            for _ in range(5):
                dx, dy = self.offset(px, py, shape, channel)
                px, py = x - dx, y - dy
            return px - x, py - y
        dx, dy = super().offset(x, y, shape, channel)
        h, w = shape
        cx, cy = x - w / 2, y - h / 2
        distance = np.hypot(cx, cy)
        plane = channel // 2
        shift = np.interp(distance / (np.hypot(h, w) / 2), self.knots, self.residuals[plane])
        gain = shift / np.maximum(distance, 1e-12)
        return dx + cx * gain + self.translations[plane][0], dy + cy * gain + self.translations[
            plane
        ][1]

    def halo(self, shape):
        extra = np.abs(self.residuals).max() + np.linalg.norm(self.translations, axis=1).max()
        return super().halo(shape) + int(np.ceil(extra))


def registration_patches(raw, pattern, nominal, shot, read):
    """Estimate two-dimensional offsets with local contrast normalization and an aperture check."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    h, w = raw.shape
    n = min(112, min(h, w) // 4 * 2)
    if n < 48:
        return [[], []]
    yy, xx = np.indices((n, n))
    cfa = np.array(bayer_phases(pattern)).reshape(2, 2)[yy % 2, xx % 2]
    masks = [cfa == c for c in range(3)]
    densities = [gaussian_filter(mask.astype("f"), 1.35) for mask in masks]
    yy, xx = yy[12:-12:2, 12:-12:2], xx[12:-12:2, 12:-12:2]
    ys = np.unique(np.linspace(0, h - n, 18).astype(int) // 2 * 2)
    xs = np.unique(np.linspace(0, w - n, 22).astype(int) // 2 * 2)

    def row(item):
        i, y = item
        found = [[], []]
        for j, x in enumerate(xs):
            patch = raw[y : y + n, x : x + n]
            if (patch > 0.96).mean() > 0.1:
                continue
            planes = [
                gaussian_filter(patch * mask, 1.35) / den for mask, den in zip(masks, densities)
            ]
            planes = [p - gaussian_filter(p, 3.1) for p in planes]
            ref = planes[1][yy, xx]
            noise = shot * max(0, float(patch.mean())) + read
            if ref.var() < max(1e-10, 0.55 * noise):
                continue
            ref = (ref - ref.mean()) / max(ref.std(), 1e-10)
            for c in (0, 2):
                dx, dy = nominal.offset(x + xx, y + yy, raw.shape, c)
                px, py = xx + dx, yy + dy
                img = planes[c]
                gy, gx = np.gradient(img)
                shift = np.zeros(2)
                for _ in range(5):
                    coords = (py + shift[1], px + shift[0])
                    v, a, b = (
                        map_coordinates(p, coords, order=1, mode="nearest") for p in (img, gx, gy)
                    )
                    sd = max(v.std(), 1e-10)
                    v = (v - v.mean()) / sd
                    g = np.stack((a.ravel(), b.ravel()), axis=1) / sd
                    # Remove gain and offset from the photometric Jacobian.
                    g -= g.mean(0)
                    g -= v.reshape(-1, 1) * (v.ravel() @ g / len(g))
                    err = (ref - v).ravel()
                    weight = 1 / np.maximum(1, np.abs(err) / 0.65)
                    gram = (g.T * weight) @ g
                    eig = np.linalg.eigvalsh(gram) / len(g)
                    if eig[0] < 0.003 or eig[0] < 0.045 * eig[1]:
                        break
                    step = np.linalg.solve(gram, (g.T * weight) @ err).clip(-1.25, 1.25)
                    shift += step
                    if (
                        np.linalg.norm(step) < 0.04
                        and (v * ref).mean() > 0.89
                        and np.linalg.norm(shift) < 4.8
                    ):
                        found[c // 2].append(
                            [x + n / 2, y + n / 2, *shift, float((v * ref).mean()), (i + 2 * j) % 4]
                        )
                        break
        return found

    fits = [[], []]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for r in pool.map(row, enumerate(ys)):
            for a, b in zip(fits, r):
                a.extend(b)
    return fits


def fit_decentered(nominal, rows, shape):
    """Fit the translation and spline in detector pixels. Hold displacement constant beyond support."""
    h, w = shape
    knots = np.linspace(0, 1, 6)
    residuals = []
    translations = []
    for records in rows:
        coeff = np.zeros(len(knots) + 1)
        if len(records) >= 16:
            xy = np.asarray(records)[:, :2] - (w / 2, h / 2)
            radius = np.linalg.norm(xy, axis=1)
            unit = xy / np.maximum(radius, 1e-9)[:, None]
            r = radius / (np.hypot(h, w) / 2)
            # No extrapolation of unobserved corner displacement.
            r = np.minimum(r, np.quantile(r, 0.96))
            b = np.stack([np.interp(r, knots, v) for v in np.eye(len(knots))[1:]], -1)
            design = np.concatenate(
                (np.tile(np.eye(2), (len(r), 1, 1)), unit[:, :, None] * b[:, None, :]), 2
            )
            d = np.asarray(records)[:, 2:4]
            smooth = np.diff(np.eye(len(knots)), 2, axis=0)[:, 1:]
            prior = np.eye(len(coeff)) * 0.3
            prior[2:, 2:] += 3 * smooth.T @ smooth
            wt = np.ones(len(d))
            for _ in range(6):
                a = design.reshape(-1, len(coeff))
                at = a.T * wt.repeat(2)
                coeff = np.linalg.solve(at @ a + prior, at @ d.ravel())
                wt = np.minimum(
                    1, 0.18 / np.maximum(1e-8, np.linalg.norm(d - design @ coeff, axis=1))
                )
            # Freeze the fitted displacement at the last supported quantile.
            bound = np.quantile(radius / (np.hypot(h, w) / 2), 0.96)

            # Insert the support boundary below, via common knots for both planes.
            residuals.append((np.r_[0, coeff[2:]].clip(-4, 4), bound))
        else:
            residuals.append((np.zeros_like(knots), 1.0))
        translations.append(tuple(coeff[:2].clip(-3, 3)))
    combined = np.unique(np.r_[knots, [v[1] for v in residuals]])
    tables = tuple(
        tuple(np.interp(np.minimum(combined, limit), knots, values)) for values, limit in residuals
    )
    return DecenteredCA(
        nominal.radii, nominal.red, nominal.blue, tuple(combined), tables, tuple(translations)
    )


def anchored_noise(estimate, shot, read):
    """Shrink one shared noise scale toward the prior, leaving the shot/read ratio unidentified."""
    if estimate.reason != "insufficient_intensity_span" or estimate.accepted_patches < 64:
        return shot, read
    x, v = estimate.reference_intensity, estimate.reference_variance
    if x is None or v is None or v <= 0 or shot * x + read <= 0:
        return shot, read
    # The sixteen spatially mixed bins are a conservative effective sample count.
    trust = len(estimate.bins) / (len(estimate.bins) + 4.0)
    scale = np.exp(trust * np.clip(np.log(v / (shot * x + read)), -np.log(16), np.log(16)))
    return float(scale * shot), float(scale * read)


def dng_radial_opcode(data):
    """Decode a single centered, distortion-only WarpRectilinear on square pixels.

    Coordinate the three maps through the green detector radius so common lens
    distortion cancels. Outside the opcode's defined destination circle use the
    last differential magnification, like the RAF evaluator.
    """
    import struct

    if len(data) < 24:
        raise ValueError("Incomplete DNG warp")
    count, opcode, _version, _flags, size, planes = struct.unpack_from(">6I", data)
    if (
        (count, opcode) != (1, 1)
        or planes not in (1, 3)
        or size != 4 + (6 * planes + 2) * 8
        or len(data) != size + 20
    ):
        raise ValueError("Expected one centered DNG WarpRectilinear opcode")
    fields = np.asarray(struct.unpack_from(">" + str(6 * planes + 2) + "d", data, 24))
    if not np.isfinite(fields).all() or not np.allclose(fields[-2:], 0.5, atol=1e-9, rtol=0):
        raise ValueError("Unsupported DNG warp center")
    coeff = fields[:-2].reshape(planes, 6)
    if np.any(coeff[:, 4:] != 0):
        raise ValueError("Tangential DNG warp needs a two-dimensional map")
    if planes == 1:
        return RadialCA((0, 1), (0, 0), (0, 0))
    t = np.linspace(0, 1, 129)
    scales = np.polynomial.polynomial.polyval(t * t, coeff[:, :4].T)
    if np.any(scales <= 0) or np.any(np.diff(t * scales, axis=1) <= 0):
        raise ValueError("Non-invertible DNG warp")
    return RadialCA(
        tuple(t * scales[1]), tuple(scales[0] / scales[1] - 1), tuple(scales[2] / scales[1] - 1)
    )


def diffraction_sigma(model, f_number):
    """Approximate diffraction-limited RGB Gaussian sigmas in native sensor pixels."""
    pitch = {"GFX100S": 43800 / 11648, "GFX 50R": 43800 / 8256, "LEICA Q2": 36000 / 8368}.get(model)
    aperture = f_number or 0
    sigma = (
        [0.437 * w * aperture / pitch for w in (0.62, 0.54, 0.46)]
        if pitch and 0 < aperture <= 64
        else None
    )
    return pitch, sigma


def embedded_field(path, shape):
    """Read only camera mappings that match the decoded visible detector grid."""
    import json
    import subprocess
    from pathlib import Path

    if Path(path).suffix.lower() == ".raf":
        return RadialCA.from_raf(
            path, extend_center=True
        ), "Fuji nine-knot table with central extension"
    if Path(path).suffix.lower() == ".dng":
        info = json.loads(
            subprocess.check_output(
                ["exiftool", "-n", "-j", "-ActiveArea", "-DefaultScale", str(path)],
                text=True,
                timeout=30,
            )
        )[0]
        area = np.fromstring(str(info.get("ActiveArea", "")), sep=" ")
        scale = np.fromstring(str(info.get("DefaultScale", "1 1")), sep=" ")
        if (
            len(area) != 4
            or tuple(area[2:] - area[:2]) != tuple(shape)
            or len(scale) != 2
            or np.any(scale != 1)
        ):
            raise ValueError("DNG active rectangle or aspect ratio differs from the visible grid")
        data = subprocess.check_output(["exiftool", "-b", "-OpcodeList3", str(path)], timeout=30)
        return dng_radial_opcode(data), "DNG WarpRectilinear relative to the green detector"
    raise ValueError("No supported embedded chromatic field")


def capture_calibration(path, raw, pattern, shot, read, standard):
    """Choose the decentered field independently for each color using spatial prediction errors."""
    import json
    import subprocess

    try:
        nominal, source = embedded_field(path, raw.shape)
    except ValueError:
        nominal = RadialCA((0, 1), (0, 0), (0, 0))
        source = "identity"
    records = registration_patches(raw, pattern, nominal, shot, read)
    errors = [[[], []], [[], []]]
    for fold in range(4):
        model = fit_decentered(
            nominal, [[r for r in rows if r[-1] != fold] for rows in records], raw.shape
        )
        for i, rows in enumerate(records):
            test = np.asarray([r for r in rows if r[-1] == fold])
            if not len(test):
                continue
            x, y = test[:, 0], test[:, 1]
            target = test[:, 2:4] + np.stack(nominal.offset(x, y, raw.shape, i * 2), 1)
            for bucket, p in zip(errors[i], (standard, model)):
                bucket.extend(
                    np.linalg.norm(target - np.stack(p.offset(x, y, raw.shape, i * 2), 1), axis=1)
                )
    # Decline to extrapolate a fit from a handful of similarly oriented edges.
    use = [len(a) >= 24 and np.median(b) < 0.9 * np.median(a) for a, b in errors]
    model = fit_decentered(nominal, records, raw.shape)
    knots = np.union1d(standard.radii, nominal.radii)
    tables = []
    residuals = []
    translations = []
    for i, (c, keep) in enumerate(zip(("red", "blue"), use)):
        p = nominal if keep else standard
        tables.append(tuple(np.interp(knots, p.radii, getattr(p, c))))
        residuals.append(model.residuals[i] if keep else tuple(0.0 for _ in model.knots))
        translations.append(model.translations[i] if keep else (0.0, 0.0))
    fitted = (
        DecenteredCA(tuple(knots), *tables, model.knots, tuple(residuals), tuple(translations))
        if any(use)
        else standard
    )
    exif = json.loads(
        subprocess.check_output(
            ["exiftool", "-n", "-j", "-Model", "-FNumber", str(path)], text=True, timeout=30
        )
    )[0]
    aperture = exif.get("FNumber") or 0
    pitch, sigma = diffraction_sigma(exif.get("Model"), aperture)
    return fitted, {
        "samples": [len(r) for r in records],
        "embedded_source": source,
        "decentered_selected": list(map(bool, use)),
        "validation_median_pixels": [
            [float(np.median(a)) if len(a) else None for a in pair] for pair in errors
        ],
        "model": exif.get("Model"),
        "f_number": aperture,
        "pitch_um": pitch,
        "diffraction_sigma_rgb_pixels": sigma,
    }
