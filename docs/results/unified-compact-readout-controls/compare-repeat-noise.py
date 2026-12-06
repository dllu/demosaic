"""Compare a fixed rank-four weight change with its full donor on identical L4 reads."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    out = Path(__file__).resolve().parent
    names = ["cfa-joint-6000", "cfa-rank4-static"]
    observations = {}
    sources = {}
    for name in names:
        src = out.parent / name / "target-domains.json"
        j = json.loads(src.read_bytes())
        sources[name] = {"receipt": digest(src), "checkpoint": j["checkpoint_sha256"]}
        rows = {}
        for row in j["rows"]:
            candidate, = row["scores"].keys() - {"Quality"}
            sample = (row["noise"], row["id"], row["observation_sha256"])
            assert sample not in rows
            rows[sample] = (row["scores"][candidate]["physical"], row["scores"]["Quality"]["physical"])
        observations[name] = rows
    full, projected = (observations[n] for n in names)
    assert full.keys() == projected.keys() and len(full) == 1536
    rng = np.random.default_rng(83201)
    stats = {}
    for level in ["low", "middle", "high"]:
        keys = sorted(k for k in full if k[0] == level)
        assert len(keys) == 512
        draws = rng.integers(512, size=(15000, 512))
        stats[level] = {}
        for metric in ["repeat_snr_db", "total_snr_db"]:
            np.testing.assert_allclose([full[k][1][metric] for k in keys], [projected[k][1][metric] for k in keys], atol=1e-6, rtol=0)
            delta = np.asarray([projected[k][0][metric] - full[k][0][metric] for k in keys])
            stats[level][metric] = {"mean_db": float(delta.mean()), "source_paired_95pct": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist()}
    result = {"program": digest(Path(__file__)), "models": sources, "comparison": "rank-four minus full donor", "units": "512 source-paired photos per noise level", "results": stats}
    (out / "repeat-rank-comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
