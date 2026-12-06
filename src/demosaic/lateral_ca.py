"""Calibrated red/blue sample positions in unrotated visible-sensor pixels."""

import json
import subprocess
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadialCA:
    """Green-grid to detector lookup, using radius as a fraction of the half diagonal."""

    radii: tuple
    red: tuple
    blue: tuple

    def __post_init__(self):
        table = np.asarray((self.radii, self.red, self.blue), dtype=float)
        if (
            table.ndim != 2
            or table.shape[1] < 2
            or not np.isfinite(table).all()
            or self.radii[0] != 0
            or np.any(np.diff(self.radii) <= 0)
        ):
            raise ValueError("Invalid radial CA calibration")
        for scale in table[1:]:
            # The radial map must be invertible inside each linear spline segment.
            slope = np.diff(scale) / np.diff(table[0])
            if (
                np.max(np.abs(scale)) > 0.025
                or np.any(1 + scale[:-1] + table[0, :-1] * slope <= 0)
                or np.any(1 + scale[1:] + table[0, 1:] * slope <= 0)
            ):
                raise ValueError("Invalid CA magnification")

    @classmethod
    def from_raf(cls, path, *, extend_center=False):
        tags = json.loads(
            subprocess.check_output(
                [
                    "exiftool",
                    "-n",
                    "-j",
                    "-Make",
                    "-ChromaticAberrationParams",
                    "-GeometricDistortionParams",
                    "-CropMode",
                    str(path),
                ],
                text=True,
                timeout=30,
            )
        )[0]
        ca = np.fromstring(str(tags.get("ChromaticAberrationParams", "")), sep=" ")
        dist = np.fromstring(str(tags.get("GeometricDistortionParams", "")), sep=" ")
        if (
            tags.get("Make", "").upper() != "FUJIFILM"
            or len(ca) != 29
            or len(dist) != 19
            or not np.array_equal(dist[1:10], ca[1:10])
        ):
            raise ValueError("Expected a Fujifilm RAF with matching nine-knot lens tables")
        crop = 1.25 if tags.get("CropMode") in (2, 4) else 1.0
        # Fuji's knots describe input radii. Express CA on the green grid,
        # preserving the common geometric distortion of the observed scene.
        radii = tuple(np.r_[0.0, crop * ca[1:10]])
        # Finite central magnification still yields zero displacement at the center.
        center = ca[[10, 19]] if extend_center else (0.0, 0.0)
        return cls(radii, tuple(np.r_[center[0], ca[10:19]]), tuple(np.r_[center[1], ca[19:28]]))

    def offset(self, x, y, shape, channel, *, inverse=False):
        """Lookup minus query, in x/y order. Inverse maps detector sites to green."""
        h, w = shape
        dx, dy = x - w / 2, y - h / 2
        radius = np.hypot(dx, dy) / np.hypot(w / 2, h / 2)
        table = (self.red, None, self.blue)[channel]
        if table is None:
            return np.zeros_like(radius), np.zeros_like(radius)
        scale = np.interp(radius, self.radii, table)
        if inverse:
            # Solve r_detector = r_green * (1 + k(r_green)) in each knot interval.
            knots = np.asarray(self.radii)
            values = np.asarray(table)
            mapped = knots * (1 + values)
            i = np.searchsorted(mapped, radius, side="right").clip(1, len(knots) - 1)
            slope = (values[i] - values[i - 1]) / (knots[i] - knots[i - 1])
            intercept = 1 + values[i - 1] - slope * knots[i - 1]
            factor = 2 / (intercept + np.sqrt(np.maximum(0, intercept**2 + 4 * slope * radius)))
            scale = np.where(radius >= mapped[-1], 1 / (1 + values[-1]), factor) - 1
        return dx * scale, dy * scale

    def halo(self, shape):
        maximum = np.abs([self.red, self.blue]).max()
        return int(np.ceil(maximum * np.hypot(*shape) / 2)) + 20


def fit_radial_residual(profile, fits, step, *, reject_incompatible=False):
    """Robustly pool observed radial pixel offsets using linear and cubic radius terms."""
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
        base = np.interp(knots, profile.radii, table)
        candidate = tuple(base + np.clip(coeff[0] + coeff[1] * knots**2, -3, 3) / step)
        if reject_incompatible:
            # A plausible pixel shift on a small sensor can imply an impossible
            # magnification. Preserve the given calibration for that color.
            try:
                RadialCA(tuple(knots), candidate, tuple(base))
            except ValueError:
                details.setdefault("rejected_channels", []).append(("red", "blue")[len(tables)])
                coeff = np.zeros(2)
                candidate = tuple(base)
        details["radial_residual_px"].append(coeff.tolist())
        tables.append(candidate)
    return RadialCA(tuple(knots), *tables), details
