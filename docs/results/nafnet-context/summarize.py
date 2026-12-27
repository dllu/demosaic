"""Summarize paired CPU diagnostics for frozen Envelope, keeping the two references."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SOURCE = Path("docs/results/nafnet-pilots/pooling-probe.json")
ORDER = ("control", "fine", "deep", "window64", "overlap64", "overlap96", "overlap128")
METRICS = {
    "far": ("outside-48-96", "counterfactual_rms_dn16"),
    "far_highpass": ("outside-48-96", "exterior_highpass_dn16"),
    "near_highpass": ("outside-6-12", "exterior_highpass_dn16"),
    "near": ("outside-6-12", "counterfactual_rms_dn16"),
    "transfer": ("intact", "signed_transfer"),
    "intact": ("intact", "error_rms_dn16"),
    "background": ("blank", "rmse_dn16"),
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def stats(data):
    x = np.array(data, dtype=np.float64)
    assert len(x.shape) == 2 and x.shape[1] == len(ORDER) and np.isfinite(x).all()
    indices = np.random.default_rng(71046).integers(len(x), size=(10000, len(x)))
    result = {}
    for i, arm in enumerate(ORDER):
        d = x[:, i] - x[:, 0]
        result[arm] = {
            "mean": float(x[:, i].mean()),
            "vs_control": float(d.mean()),
            "lower_count": int((d < 0).sum()),
            "paired95": np.percentile(d[indices].mean(1), [2.5, 97.5]).tolist(),
        }
    return result


def main():
    control = json.loads(SOURCE.read_text())
    provenance = {str(SOURCE): digest(SOURCE)}

    def get(name):
        p = ROOT / name
        provenance[name] = digest(p)
        return json.loads(p.read_text())

    data = {}
    for arm in ORDER:
        if arm in ("control", "window64"):
            continue
        for key in ("wires", "photos"):
            r = get(f"{arm.removeprefix('overlap')}-{key}.json")
            assert r["source"] == digest(SOURCE) and r["panel"] == key
            assert r["checkpoint"] == control["checkpoint_sha256"]
            if arm.startswith("overlap"):
                assert r["width"] == int(arm[7:]) and r["stride"] == 32
                if arm == "overlap128":
                    assert r["script"] == digest(ROOT / "matched.py")
                    assert r["overlap"] == digest(ROOT / "overlap.py")
                else:
                    assert r["script"] == digest(ROOT / "overlap.py")
                assert r["probe"] == digest(ROOT / "probe.py")
            else:
                assert r["script"] == digest(ROOT / "probe.py")
                assert r["windows"] == (
                    [64] * 3 + [128] * 2 if arm == "fine" else [128] * 3 + [64] * 2
                )
            assert len(r["rows"]) == (96 if key == "wires" else 112)
            data[arm, key] = r["rows"]
    results = defaultdict(list)
    for i, row in enumerate(control["wires_rows"]):
        arms = []
        for arm in ORDER:
            if arm in ("control", "window64"):
                arms.append(row[arm])
            else:
                r = data[arm, "wires"][i]
                assert r["seed"] == row["seed"]
                arms.append(r["scores"])
        for metric, (area, key) in METRICS.items():
            results[metric].append([v[area][key] for v in arms])
    photos = defaultdict(dict)
    for i, row in enumerate(control["photo_rows"]):
        db = []
        for arm in ORDER:
            if arm in ("control", "window64"):
                db.append(row[arm + "_db"])
            else:
                r = data[arm, "photos"][i]
                assert all(r[k] == row[k] for k in ("input_sha256", "id", "condition", "pattern"))
                db.append(r["db"])
        photos[row["condition"]][row["id"]] = db
    assert len(photos) == 7 and all(len(x) == 16 for x in photos.values())
    for condition, values in photos.items():
        results[condition] = [values[i] for i in sorted(photos["shadows"])]
    results["ordinary"] = np.mean(
        [results[k] for k in photos if k not in ("highlights", "adc-only")], axis=0
    )
    rows = []
    for name in ("shift.json", "shift128.json"):
        shifts = get(name)
        assert shifts["checkpoint"] == control["checkpoint_sha256"]
        assert all(digest(ROOT / script) == sha for script, sha in shifts["scripts"].items())
        rows.extend(shifts["rows"])
    for name in ("probe.py", "overlap.py", "shift.py", "matched.py", "matched_shift.py"):
        provenance[name] = digest(ROOT / name)
    entries = {(r["seed"], r["arm"]): r["rms_dn16"] for r in rows}
    assert len(entries) == len(rows) == 12 * len(ORDER)
    results["shift"] = [[entries[i, k] for k in ORDER] for i in range(770220, 770232)]
    summary = {k: stats(v) for k, v in results.items()}
    for k, v in summary.items():
        print(k, [round(v[a]["mean"], 5) for a in ORDER])
    report = {
        "checkpoint": control["checkpoint_sha256"],
        "hashes": provenance,
        "paired95": "Percentile bootstrap on paired differences by seed or source. 10000 resamples with seed 71046. Descriptive only.",
        "arms": ORDER,
        "measures": summary,
    }
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
