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
    assert set(scenes) == {"platform", "cab", "bark", "fur", "commons-sheet", "ifc", "plaque"}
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


def test_ifc_readme_baselines_match_fixed_inputs_and_native_panel_sizes():
    folder = ROOT / "docs/comparisons/ifc"
    registry = read("configs/fixed-qualitative.json")
    scene = registry["scenes"]["ifc"]
    baseline = folder / "baselines/manifest.json"
    sources = json.loads(baseline.read_text())
    receipt = json.loads((folder / "ifc-methods.json").read_text())
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == receipt["baselines_sha256"]
    assert sources["raw_sha256"] == registry["sources"][scene["input"]]["sha256"]
    assert sources["display_ev"] == scene["display_ev"]
    assert set(receipt["modes"]) == {"fast", "quality"}
    for name, region in sources["regions"].items():
        assert region["sensor_xywh"] == scene["regions"][name]["sensor_xywh"]
        for source in region["panels"].values():
            panel = baseline.parent / source["file"]
            assert hashlib.sha256(panel.read_bytes()).hexdigest() == source["sha256"]
            with Image.open(panel) as image:
                assert image.size == tuple(region["display_crop_xywh"][2:])
    for name, digest in receipt["boards_sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_registered_star_transitions_pass_the_same_field_geometric_control():
    scene = read("configs/fixed-qualitative.json")["scenes"]["plaque"]
    region = scene["regions"]["celebration"]
    assert region["sensor_xywh"] == [8780, 3541, 475, 244]
    assert region["camera_jpeg"]["xywh"] == [8772, 3536, 475, 244]
    assert scene["display_ev"] == 2
    report = read("docs/comparisons/celebration/metrics.json")
    joint = report["metrics"]["Joint CFA"]
    geometric = report["metrics"]["Quality + same radial field"]
    spec = region["star_profile"]
    rows = [spec["row_in_crop"], *spec["verification_rows"]]
    assert len(rows) == 5
    for row in map(str, rows):
        assert len(joint[row]) == 6
        for edge, base in zip(joint[row], geometric[row], strict=True):
            assert edge["crossing_counts"] == [1] * 9
            assert edge["undershoot_overshoot_reversal"] == [[0, 0, 0]] * 3
            assert edge["extended_reversal"] == [0, 0, 0]
            assert edge["midpoint_spread"] < 0.001
            for width, control in zip(edge["width_rgb"], base["width_rgb"], strict=True):
                assert 0 < width < 0.5 * control
