"""Attribute paired PSNR changes to additive errors on the 96 held-out photos."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attribution(reference, candidate):
    """Integrate the log of total error along the line between the two MSE vectors."""
    total_change = reference[:, 0] - candidate[:, 0]
    ratio_change = total_change / candidate[:, 0]
    scale = np.divide(
        np.log1p(ratio_change),
        total_change,
        out=1 / candidate[:, 0],
        where=total_change != 0,
    )
    parts = (reference[:, 1:] - candidate[:, 1:]) * scale[:, None] * (10 / np.log(10))
    direct = 10 * np.log10(reference[:, 0] / candidate[:, 0])
    np.testing.assert_allclose(parts.sum(axis=1), direct, atol=1e-4, rtol=1e-4)
    return np.column_stack((direct, parts))


def main():
    output = Path(__file__).resolve().parent
    receipt = output / "validation-bayer.json"
    source = output / "validation-bayer-rows.json.gz"
    inputs = json.loads(receipt.read_text())
    assert digest(source) == inputs["observations"]
    rows = json.loads(gzip.decompress(source.read_bytes()))
    assert len({row["id"] for row in rows}) == inputs["sources"] == 96
    rng = np.random.default_rng(270518)
    results = {}
    candidate = "cfa-joint-6000"
    for lens in ["all", "circular", "matched-gaussian", "focused"]:
        examples = [row for row in rows if lens == "all" or row["pupil"] == lens]
        samples = rng.integers(len(examples), size=(15000, len(examples)))
        results[lens] = {}
        for baseline in ["circular-pupil-576", "Quality"]:
            domains = {}
            for space in ["sensor", "display", "local chroma"]:
                parent = np.asarray([row["models"][baseline][space] for row in examples])
                child = np.asarray([row["models"][candidate][space] for row in examples])
                components = attribution(parent, child)
                domains[space] = {
                    "count": len(examples),
                    "mean_db": components.mean(axis=0).tolist(),
                    "paired_95pct": np.quantile(components[samples].mean(axis=1), [0.025, 0.975], axis=0).T.tolist(),
                }
            results[lens][baseline] = domains
    report = {
        "decomposition": "Logarithmic mean applied to the difference of per-source MSE components, then averaged equally over photographs",
        "columns": ["total", *inputs["columns"][1:]],
        "sampling_unit": "source photograph",
        "bootstrap_draws": 15000,
        "inputs_sha256": digest(receipt),
        "observations_sha256": digest(source),
        "checkpoints": inputs["models"],
        "candidate": candidate,
        "program_sha256": digest(Path(__file__)),
        "results": results,
    }
    (output / "crossed-error-attribution.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
