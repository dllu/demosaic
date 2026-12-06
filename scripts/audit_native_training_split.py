"""Check exact identities in the native-backbone training and evaluation inventories."""

import argparse
import json
from pathlib import Path

from benchmark_sensor_backbones import digest
from evaluate_packed_research import CANONICAL, INDEX_SHA


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    q = Path(cfg["manifest"])
    repeat = Path("docs/results/spectral-ca-boundary-v1/confirm-snr-plan.json")
    if digest(q) != cfg["manifest_sha256"] or digest(CANONICAL) != INDEX_SHA:
        raise ValueError("Changed QI or primary inventory")
    with q.open() as stream:
        splits = {r["id"]: r["split"] for r in map(json.loads, stream)}
    canonical = json.loads(CANONICAL.read_text())["records"]
    photo = {
        s
        for r in canonical
        if r["stage"] == "photo"
        for s in r["context"]["ids"]
        if not s.startswith("synthetic-")
    }
    repeated = {r["id"] for r in json.loads(repeat.read_text())["rows"]}
    if (
        len(photo) != 427
        or len(repeated) != 512
        or any(splits.get(i) != "val" for i in photo | repeated)
    ):
        raise ValueError("Photo eval membership overlaps training or has changed")
    cameras = {r["context"]["scene"] for r in canonical if r["stage"] in ("known", "unseen")}
    root = Path(".cache/unified-v10/data")
    files = {
        n: root / n / "index.json"
        for n in ("native", "paired", "pixelshift/train", "pixelshift/test")
    }
    banks = {n: json.loads(p.read_text()) for n, p in files.items()}
    measured = {n: set(banks[n]["sources"]) for n in ("native", "paired")}
    pixel = {
        n: {r["scene"] for r in banks["pixelshift/" + n]["sources"]} for n in ("train", "test")
    }
    if len(cameras) != 9 or any(cameras & train for train in measured.values()):
        raise ValueError("Measured camera scene shared between training and evaluation")
    if pixel["train"] & pixel["test"] or pixel["test"] != {5, 10, 13, 49, 98}:
        raise ValueError("PixelShift evaluation split changed")
    result = {
        "qi_training_ids": sum(v == "train" for v in splits.values()),
        "canonical_photos_in_validation": len(photo),
        "six_read_photos_in_validation": len(repeated),
        "measured_camera_test_scenes": sorted(cameras),
        "measured_camera_training_scenes": {n: len(s) for n, s in measured.items()},
        "shared_measured_camera_scenes": {n: sorted(s & cameras) for n, s in measured.items()},
        "pixelshift_train_scene_count": len(pixel["train"]),
        "pixelshift_test_scene_ids": sorted(pixel["test"]),
        "shared_pixelshift_scenes": sorted(pixel["train"] & pixel["test"]),
        "sources": {
            str(p): digest(p) for p in (*files.values(), q, CANONICAL, repeat, Path(__file__))
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
