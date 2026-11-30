"""Repeated lens-capped sensor measurements and camera-specific read-noise shape."""

import numpy as np
from scipy.optimize import minimize_scalar


def measure(stack):
    """T x H x W, same Bayer plane and physical crop throughout."""
    n, _, width = stack.shape
    fixed = stack.mean(0, dtype=np.float64)
    centered = stack - fixed
    rows = centered.mean(-1, keepdims=True)
    residual = centered - rows
    read = float(np.mean(residual**2) * n / (n - 1) * width / (width - 1))
    row = max(0.0, float(np.mean(rows**2) * n / (n - 1)) - read / width)
    p1, p25, p75, p99 = np.quantile(residual, [0.01, 0.25, 0.75, 0.99])

    def ratio(lam):
        def q(p):
            if abs(lam) < 1e-8:
                return np.log(p / (1 - p))
            return (p**lam - (1 - p) ** lam) / lam

        return q(0.99) / q(0.75)

    observed = (p99 - p1) / max(p75 - p25, 1e-16)
    fit = minimize_scalar(
        lambda x: (ratio(x) - observed) ** 2, bounds=(-0.45, 0.22), method="bounded"
    )
    return {
        "read_variance": read,
        "row_variance": row,
        "bias": float(np.median(fixed)),
        "hot_fraction": float(np.mean(fixed > np.median(fixed) + 8 * np.sqrt((read + row) / n))),
        "residual_p01_p25_p75_p99": [float(x) for x in (p1, p25, p75, p99)],
        "tukey_lambda_approx": float(fit.x) if p75 > p25 else None,
    }


def noise_shape(calibration):
    """Pool dark ROIs by CFA phase. Preserve the caller's shot and total read variance."""
    phase_rows = [
        [row for row in calibration["observations"] if row["phase"] == p] for p in range(4)
    ]
    if any(not rows for rows in phase_rows):
        raise ValueError("A dark calibration requires all four measured Bayer phases")

    def medians(key):
        values = np.array([np.median([row[key] for row in rows]) for rows in phase_rows])
        if not np.isfinite(values).all():
            raise ValueError("Camera dark measurements must be finite")
        return values

    read, row = medians("read_variance"), medians("row_variance")
    total = read + row
    if np.any(total <= 0) or np.any(read < 0) or np.any(row < 0):
        raise ValueError("Dark calibration has invalid temporal variance")
    return {
        "cfa": calibration["cfa"],
        "read_gain": (total / total.mean()).tolist(),
        "row_fraction": (row / total).tolist(),
        "lambda": medians("tukey_lambda_approx").tolist(),
    }
