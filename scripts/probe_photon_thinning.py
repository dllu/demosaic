"""Measure whether a split of a single observed ADC sample gives independent training targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rng = np.random.default_rng(526414)
    rows = []
    for electrons in (1, 8, 40, 380):
        for read_sd, ceiling in [(0, None), (2, None), (2, 400)]:
            n = 200000
            photons = rng.poisson(electrons, size=n)
            measured = photons + rng.normal(0, read_sd, n)
            measured = np.rint(measured).clip(0, ceiling).astype(int)
            a = rng.binomial(measured, 0.5)
            b = measured - a
            # A train/test split of independent sites evaluates an empirical linear TTA update.
            slope = np.cov(a[: n // 2], b[: n // 2], ddof=0)[0, 1] / a[: n // 2].var()
            predicted = b[: n // 2].mean() + slope * (a[n // 2 :] - a[: n // 2].mean())
            truth = electrons / 2
            rows.append(
                {
                    "electrons": electrons,
                    "read_sd_e": read_sd,
                    "ceiling_e": ceiling,
                    "samples": n,
                    "split_correlation": float(np.corrcoef(a, b)[0, 1]),
                    "learned_slope": float(slope),
                    "exact_target_mse": float(np.mean((predicted - truth) ** 2)),
                    "constant_predictor_mse": float((b[: n // 2].mean() - truth) ** 2),
                }
            )
    args.output.write_text(
        json.dumps({"seed": 526414, "source_sha256": sha(Path(__file__)), "rows": rows}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
