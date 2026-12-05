"""Measure registered helipad rim response, shifted tiles, and all open-sky regions."""

import argparse
import json
from pathlib import Path

import numpy as np

from demosaic.io import read_raw
from fixed_qualitative import CACHE, REGISTRY, checked, sha
from report_fixed_qualitative import ifc_profile_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    registry = json.loads(REGISTRY.read_text())
    scene = registry["scenes"]["ifc"]
    source = registry["sources"][scene["input"]]
    raw, _ = read_raw(checked(CACHE / "sources" / Path(source["path"]).name, source["sha256"]))
    assert scene["rotation_ccw"] == 90
    x, y, w, h = scene["regions"]["helipad"]["portrait_xywh"]
    helipad = np.rot90(raw)[y : y + h, x : x + w] * 65535
    result = {
        "registry_sha256": sha(REGISTRY),
        "raw_sha256": source["sha256"],
        "metric_source_sha256": sha(Path(__file__).with_name("report_fixed_qualitative.py")),
        "runs": {},
    }
    for name in args.runs:
        run = CACHE / "runs" / name
        receipt = json.loads((run / "receipt.json").read_text())
        assert receipt["registry_sha256"] == result["registry_sha256"]
        result["runs"][name] = record = {
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "receipt_sha256": sha(run / "receipt.json"),
            "profiles": {},
        }
        for profile in scene["profiles"]:

            def linear(region, shifted=False, *, profile=profile, run=run, cases=receipt["cases"]):
                key = f"ifc/{profile}/{region}"
                stem, field = (
                    ("shifted", "shifted_sensor_chw_sha256")
                    if shifted
                    else ("linear", "sensor_chw_sha256")
                )
                data = cases[key]
                assert data["noise"] == registry["profiles"][profile]
                pixels = np.load(checked(run / key / (stem + ".npy"), data[field]))
                return np.rot90(pixels, axes=(1, 2)) * 65535

            record["profiles"][profile] = ifc_profile_metrics(scene, helipad, linear)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
