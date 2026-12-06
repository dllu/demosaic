"""Measure native sky structure in the same linear RAW windows for every decoder."""

from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import gaussian_filter


HERE = Path(__file__).resolve().parent
RUNS = Path(".cache/fixed-qualitative/runs")
MODELS = [
    "plaque-v1-quality",
    "circular-pupil-576",
    "psf-initialized-32000",
    "cfa-joint-6000",
    "cfa-rank4-static",
    "channel-student-512",
    "exposure-conditioned-384",
    "green-evidence-384",
]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def bands(chw):
    # This crop contains real sky. Smooth shading and random texture share a band.
    green = chw[1]
    channels = np.stack([green, chw[0] - green, chw[2] - green])
    fine = gaussian_filter(channels, (0, 1, 1))
    broad = gaussian_filter(channels, (0, 4, 4))
    fields = {}
    for name, residual in [("highpass_s1", channels - fine), ("band_s1_s4", fine - broad)]:
        interior = residual[:, 12:-12, 12:-12]
        fields[name] = {"green": rms(interior[0]), "chroma": rms(interior[1:])}
    return fields


def main():
    records = {}
    scene_metadata = {}
    registry = sha(Path("configs/fixed-qualitative.json"))
    for tag in MODELS:
        loc = RUNS / tag
        receipt = loc / "receipt.json"
        model = json.loads(receipt.read_bytes())
        assert model["registry_sha256"] == registry
        results = {}
        for case, row in model["cases"].items():
            if "open-sky-" not in case and not case.endswith("/overcast-sky"):
                continue
            metadata = {k: row[k] for k in ["sensor_xywh", "noise", "display_ev"]}
            assert metadata == scene_metadata.setdefault(case, metadata)
            path = loc / case / "linear.npy"
            assert sha(path) == row["sensor_chw_sha256"]
            chw = np.asarray(np.load(path), dtype=np.float64)
            results[case] = bands(chw * 65535)
        assert len(results) == 13
        records[tag] = {"checkpoint": model["checkpoint_sha256"], "receipt_sha256": sha(receipt), "windows": results}
    output = {
        "registry": registry,
        "program": sha(Path(__file__)),
        "units": "DN16 in linear camera RGB before display exposure",
        "bands": "Original minus Gaussian sigma 1, and Gaussian sigma 1 minus Gaussian sigma 4; 12-pixel interior",
        "chroma": "pooled RMS of R-G and B-G",
        "scene_metadata": scene_metadata,
        "models": records,
    }
    (HERE / "native-sky.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
