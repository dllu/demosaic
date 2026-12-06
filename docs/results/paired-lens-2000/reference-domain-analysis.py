"""Paired source bootstrap of three reference policies on the same Bayer observations."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    data_path = root / "reference-domain-rows.json.gz"
    with gzip.open(data_path, "rt") as handle:
        study = json.load(handle)
    historical_path = root / "confirm-snr.json"
    historical = json.loads(historical_path.read_text())
    assert study["candidate"] == historical["checkpoint_sha256"]
    frozen = {(r["id"], r["noise"]): r for r in historical["rows"]}
    assert len(frozen) == 1536
    groups = {}
    for row in study["rows"]:
        ref = frozen[row["id"], row["noise"]]
        assert row["observation"] == ref["observation_sha256"]
        for who, historical_name in [("Quality", "Quality"), ("paired2000", "paired-lens-2000")]:
            assert np.isclose(row[who]["original"]["total_snr_db"],
                              ref["scores"][historical_name]["total_snr_db"], rtol=0, atol=.001)
        groups.setdefault(row["noise"], []).append(row)
    out = {}
    for level, rows in groups.items():
        rows = sorted(rows, key=lambda r: r["id"])
        assert len({r["id"] for r in rows}) == 512
        for group, selected in [
            ("all", rows),
            ("without_overrange", [r for r in rows if r["reference_clipped"] == 0]),
            ("with_overrange", [r for r in rows if r["reference_clipped"] > 0]),
        ]:
            # All policies see the same resampled source IDs. Six dependent
            # redraws of one source enter the statistic through its joint SNR.
            rng = np.random.default_rng(610732)
            indices = rng.integers(len(selected), size=(10000, len(selected)))
            for policy in ("original", "radiance", "reference_white"):
                scores = np.array([[r[k][policy]["total_snr_db"] for k in ("Quality", "paired2000")]
                                   for r in selected])
                delta = scores[:, 1] - scores[:, 0]
                out[f"{group}/{policy}/{level}"] = dict(
                    sources=len(selected), quality=float(scores[:, 0].mean()),
                    candidate=float(scores[:, 1].mean()), mean_delta=float(delta.mean()),
                    ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist(),
                    wins=int((delta > 0).sum()),
                )
    result = dict(checkpoint=study["candidate"], quality=study["quality"], plan=study["plan"],
                  crop_archive=study["archive"], rows_gzip=digest(data_path),
                  reference_run=digest(historical_path), score_source=study["source"],
                  analysis=digest(Path(__file__)), seed=610732, replicates=10000,
                  policies=study["policies"], results=out)
    (root / "reference-domain-analysis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
