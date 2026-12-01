"""Public coverage and registration checks do not require access to the private RAWs."""

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


def test_standing_registration_and_published_reference_panels():
    suite = read("configs/fixed-qualitative.json")
    scenes = suite["scenes"]
    assert set(scenes) == {"platform", "cab", "bark", "fur", "commons-sheet", "ifc"}
    for row in read("configs/gfx-qualitative-20231231.json")["regions"]:
        entry = scenes["platform"]["regions"][row["name"]]
        assert entry["sensor_xywh"] == row["noisy_xy"] + [row["size"]] * 2
        assert entry["reference_xywh"] == row["reference_xy"] + [row["size"]] * 2
    for row in read("configs/gfx-green-mesh-20231231.json")["regions"]:
        entry = scenes["cab"]["regions"][row["name"]]
        assert entry["sensor_xywh"] == row["noisy_raw_xywh"]
        assert entry["reference_xywh"] == row["reference_raw_xywh"]
    for region in scenes["ifc"]["regions"].values():
        x, y, w, h = region["portrait_xywh"]
        assert region["sensor_xywh"] == [11662 - y - h, x, h, w]
    sizes = {}
    for name, source in suite["boards"].items():
        path = ROOT / source["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
        with Image.open(path) as image:
            sizes[name] = image.size
    for scene in scenes.values():
        for region in scene["regions"].values():
            _, _, w, h = region.get("portrait_xywh", region["sensor_xywh"])
            for board, x, y in region["panels"].values():
                width, height = sizes[board]
                assert 0 <= x <= width - w and 0 <= y <= height - h
