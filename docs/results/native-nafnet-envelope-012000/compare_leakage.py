"""Compare the matched interventions for the two 26-block experiments."""

import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(path, study):
    methods = ("locality", "envelope")
    data = {}
    checks = {}
    for method in methods:
        directory = path.parent / f"native-nafnet-{method}-012000"
        name = f"nafnet-{method}-012000"
        file = directory / f"{study}.json"
        receipt = load(file)
        assert receipt["sources"][name] == load(directory / "training.json")["checkpoint_sha256"]
        assert receipt["coupled_photons"] and receipt["continuing_cross_wire"] == (
            study == "crossing-leakage"
        )
        assert len(receipt["rows"]) == 96
        checks[method] = sha(file)
        common = {k: v for k, v in receipt.items() if k not in ("sources", "summary", "rows")}
        rows = {(r["case"], r["seed"]): r["methods"] for r in receipt["rows"]}
        assert len(rows) == 96
        controls = {k: v["Quality"] for k, v in rows.items()}
        if method == "locality":
            settings = common
            reference = controls
        else:
            assert common == settings and controls == reference
        data[method] = {k: v[name] for k, v in rows.items()}
    keys = sorted(reference)
    draws = np.random.default_rng(39615).integers(len(keys), size=(10000, len(keys)))
    scores = {}
    for zone, metrics in reference[keys[0]].items():
        scores[zone] = {}
        for metric in metrics:
            values = {
                name: np.array([group[k][zone][metric] for k in keys])
                for name, group in {"Quality": reference, **data}.items()
            }
            delta = values["envelope"] - values["locality"]
            scores[zone][metric] = {
                "means": {name: float(x.mean()) for name, x in values.items()},
                "envelope_minus_locality": float(delta.mean()),
                "paired_95pct": np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist(),
                "lower_count": int((delta < 0).sum()),
            }
    return {"receipts_sha256": checks, "pairs": len(keys), "scores": scores}


if __name__ == "__main__":
    path = Path(__file__).resolve().parent
    result = {
        "method": "Mean paired change by case and seed, 10000 bootstrap resamples of 96 pairs with seed 39615. Intervals are descriptive and unadjusted for multiple comparisons.",
        "script_sha256": sha(Path(__file__)),
        **{key: compare(path, key) for key in ("boundary-leakage", "crossing-leakage")},
    }
    (path / "paired-leakage.json").write_text(json.dumps(result, indent=2) + "\n")
