"""Summarize the two optical endpoints and their controls from completed, hash-bound replays."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fixed_qualitative import sha

ROOT = Path("docs/results")
READOUT = "ca-optical-inverse-v1"
JOINT = "ca-optical-joint-v1"
BOUNDARY = "spectral-ca-boundary-v1"


def summarize(output):
    sources = {}

    def read(path):
        sources[str(path)] = sha(path)
        return json.loads(path.read_text())

    models = {}
    for name in (BOUNDARY, READOUT, JOINT):
        folder = ROOT / name
        weight_record = "composition.json" if name == BOUNDARY else "training.json"
        digest = read(folder / weight_record)["checkpoint_sha256"]
        primary = read(folder / "primary.json")
        assert primary["checkpoint"]["sha256"] == digest
        fixed = read(folder / "native-checks.json")["models"]["Spectral CA"]
        assert fixed["checkpoint"] == digest
        edges = fixed["star_metrics"]["60"]
        contrast = read(folder / "cab-contrast.json")["cases"]
        transfer = read(folder / "boundary-transfer.json")["scenarios"]
        optics = read(folder / "physical-optics.json")["means"]
        label = {
            BOUNDARY: "spectral-ca-boundary",
            READOUT: "spectral-ca-optical",
            JOINT: "spectral-ca-optical-joint",
        }[name]
        snr_path = (
            ROOT / JOINT / "boundary-snr-a100.json"
            if name == BOUNDARY
            else folder / "confirm-snr-a100.json"
        )
        snr = read(snr_path)
        assert snr["checkpoint_sha256"] == digest and snr["sources"] == 512
        if name == BOUNDARY:
            controls = snr
        else:
            assert snr["plan_sha256"] == controls["plan_sha256"]
            for r, c in zip(snr["rows"], controls["rows"], strict=True):
                assert r["id"] == c["id"] and r["noise"] == c["noise"]
                assert r["observation_sha256"] == c["observation_sha256"]
        models[name] = {
            "checkpoint_sha256": digest,
            "canonical_db": primary["means"],
            "snr512_vs_quality": snr["summary"],
            "cab_contrast": {
                key: [v["coherent_relative_contrast"] for v in c["models"][name]["metrics"]]
                for key, c in contrast.items()
            },
            "central_star_edge_width_px": float(np.mean([e["width_rgb"] for e in edges])),
            "star_midpoint_spread_px": float(np.mean([e["midpoint_spread"] for e in edges])),
            "sky_display_rms_vs_quality": fixed["sky"]["display_rgb_rms_codes"],
            "outside_6_12": {s: v["scores"][label]["means"][1] for s, v in transfer.items()},
            "physical_optics_db": {k: m[label]["linear_psnr_db"] for k, m in optics.items()},
        }
        if name != BOUNDARY:
            paired = {}
            for level in snr["summary"]:
                delta = np.asarray(
                    [
                        r["scores"][label]["total_snr_db"]
                        - c["scores"]["spectral-ca-boundary"]["total_snr_db"]
                        for r, c in zip(snr["rows"], controls["rows"], strict=True)
                        if r["noise"] == level
                    ]
                )
                assert len(delta) == 512
                draws = np.random.default_rng(4562).choice(delta, (10000, len(delta))).mean(1)
                paired[level] = {
                    "mean_delta_db": float(delta.mean()),
                    "simultaneous_95pct": np.percentile(draws, [2.5 / 3, 100 - 2.5 / 3]).tolist(),
                }
            models[name]["snr512_vs_boundary"] = paired
            study = read(folder / "field-optics.json")
            assert study["sha256"]["optical"] == digest
            rows = study["rows"]
            indices = np.random.default_rng(4562).integers(len(rows), size=(12000, len(rows)))
            fields = {}
            for method in ("Blind", "Known sigma", "Known sigma + aligned mask"):
                field_rows = [r["metrics"] for r in rows]
                deltas = np.array(
                    [
                        m[method]["linear_psnr_db"] - m["Boundary"]["linear_psnr_db"]
                        for m in field_rows
                    ]
                )
                fields[method] = {
                    **study["mean"][method],
                    "paired_95pct_delta_vs_boundary_db": np.percentile(
                        deltas[indices].mean(1), [2.5, 97.5]
                    ).tolist(),
                    "wins_vs_boundary": int((deltas > 0).sum()),
                }
            models[name]["field_optics96"] = fields

    trials = read(ROOT / READOUT / "timings.json")
    times = defaultdict(lambda: defaultdict(list))
    for r in trials:
        assert r["seconds"] > 0
        times[r["label"]][r["scene"]].append(r["seconds"])
    assert (
        len(times) == 5
        and all(len(rows) == 2 for scopes in times.values() for rows in scopes.values())
        and all(set(scopes) == {"cab", "plaque"} for scopes in times.values())
    )
    result = {
        "script_sha256": sha(Path(__file__)),
        "sources_sha256": sources,
        "models": models,
        "cli_median_seconds": {
            name: {scene: float(np.median(values)) for scene, values in scopes.items()}
            for name, scopes in times.items()
        },
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
