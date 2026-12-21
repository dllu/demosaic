"""Validate the published native panels without access to private sensor files."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_unified_gallery import (
    BUNDLED,
    OUT,
    REGISTRY,
    RESULT,
    RUNS,
    S2,
    check_case,
    make_board,
    read_panel,
)
from fixed_qualitative import load_json, native_crop, sha

from demosaic.release_models import mode_digest


def test_gallery_identity_coverage_and_native_pixels():
    manifest = load_json(OUT / "gallery.json")
    registry = load_json(REGISTRY)
    assert manifest["registry_sha256"] == sha(REGISTRY)
    assert manifest["sources"] == {k: v["sha256"] for k, v in registry["sources"].items()}
    assert set(manifest["runs"]) == set(RUNS)
    for label, (mode, run, receipt) in RUNS.items():
        r = manifest["runs"][label]
        assert (r["mode"], r["run"], r["receipt_sha256"]) == (mode, run, receipt)
        expected = (
            load_json(RESULT / "checkpoint.json")["sha256"] if label == S2 else mode_digest(mode)
        )
        assert r["checkpoint_sha256"] == expected
    coverage = {}
    for scene, spec in registry["scenes"].items():
        for profile in spec["profiles"]:
            for region, roi in spec["regions"].items():
                key = f"{scene}/{profile}/{region}"
                data = manifest["cases"][key]
                check_case(data, spec, roi, registry["profiles"][profile])
                assert data["rotation_ccw"] == spec.get("rotation_ccw", 0)
                assert data["models"].keys() == RUNS.keys()
                coverage[key] = set()
    assert coverage.keys() == manifest["cases"].keys()
    assert len(coverage) == 37
    gallery = (OUT / "README.md").read_text()
    for name, board in manifest["boards"].items():
        assert f"]({name}.png)" in gallery
        image = read_panel(OUT / f"{name}.png", board["sha256"])
        for cell in board["cells"]:
            key = cell["case"]
            data = manifest["cases"][key]
            pixels = native_crop(image, cell["board_xywh"])
            x, y, w, h = cell["display_crop_xywh"]
            assert pixels.size == (w, h)
            full = data["sensor_xywh"][2:]
            if data["rotation_ccw"]:
                full = full[::-1]
            assert 0 <= x <= full[0] - w and 0 <= y <= full[1] - h
            if [w, h] == full:
                coverage[key].add(cell["panel"])
        if name.endswith("grid-shift"):
            assert {c["panel"] for c in board["cells"] if c["row"] >= 3} == set(RUNS)
    for panels in coverage.values():
        assert set(RUNS) <= panels


def test_exact_targets_and_readme_subset_match_full_boards():
    manifest = load_json(OUT / "gallery.json")
    exact = {}
    for subject, profile in (
        ("bark", "iso12800"),
        ("fur", "iso12800"),
        ("almaty-rooftops", "iso6400"),
        ("handorf-facade", "iso6400"),
    ):
        name = f"{subject}-{profile}"
        with Image.open(OUT / f"{name}.png") as image:
            cells = manifest["boards"][name]["cells"]
            pixels = {
                c["panel"]: np.asarray(native_crop(image, c["board_xywh"]), dtype=float)
                for c in cells
            }
        case = cells[0]["case"]
        exact[case] = pixels
        values = manifest["cases"][case]["display_rgb8_psnr_db"]
        for label, score in values.items():
            mse = np.mean((pixels[label] - pixels["Exact target"]) ** 2)
            assert score == pytest.approx(10 * np.log10(255**2 / mse))
    with Image.open(OUT / "bark-fur.png") as image:
        for cell in manifest["boards"]["bark-fur"]["cells"]:
            np.testing.assert_array_equal(
                native_crop(image, cell["board_xywh"]), exact[cell["case"]][cell["panel"]]
            )


def test_mesh_registration_and_checkpoint_hashes():
    gallery = load_json(OUT / "gallery.json")
    contrast = load_json(OUT / "cab-contrast.json")
    assert contrast["config_sha256"] == sha(ROOT / "configs/gfx-green-mesh-20231231.json")
    assert set(contrast["cases"]) == {key for key in gallery["cases"] if key.startswith("cab/")}
    for key, values in contrast["cases"].items():
        case = gallery["cases"][key]
        assert values["roi"] == case["sensor_xywh"]
        for label, run in gallery["runs"].items():
            metrics = values["models"][run["run"]]
            assert metrics["sensor_sha256"] == case["models"][label]["sensor_chw_sha256"]
            assert metrics["checkpoint"] == run["checkpoint_sha256"]


def test_extra_camera_crops_are_separate_replays():
    runs = load_json(OUT / "gallery.json")["runs"]
    extra = load_json(OUT / "three-cameras.json")
    selection = ROOT / "configs/real-camera-qualitative.json"
    assert extra["selection_sha256"] == sha(selection)
    assert extra["png_sha256"] == sha(OUT / "three-cameras.png")
    for role, name in (("candidate", S2), ("parent", BUNDLED), ("quality", "Quality")):
        assert extra[f"{role}_sha256"] == runs[name]["checkpoint_sha256"]
    for scene in load_json(selection):
        case = extra["cases"][scene["id"]]
        assert case["source_sha256"] == scene["source_sha256"]
        assert case["noise"] == {key: scene[key] for key in ("shot", "read")}
        assert case["display_ev"] == scene["display_exposure"]
        assert set(case["crops"]) == {r["name"] for r in scene["regions"]}
        for crop in case["crops"].values():
            assert crop["sensor_xywh"][2:] == [160, 160]
            assert set(crop["native_rgb_f32_sha256"]) == {"Quality", BUNDLED, S2}
    gain = load_json(OUT / "camera-gains.json")
    assert gain["prediction_receipt_sha256"] == sha(OUT / "three-cameras.json")
    assert gain["board"]["sha256"] == sha(OUT / "camera-gains.png")
    assert gain["selection_sha256"] == sha(selection)
    for scene in load_json(selection):
        assert 2 ** gain["display_ev"][scene["id"]] == scene["display_exposure"]
    assert len(gain["board"]["cells"]) == 24
    lights = load_json(OUT / "ornament-lights.json")
    assert lights["original_receipt_sha256"] == sha(OUT.parent / "clipped-lights/ornaments.json")
    assert lights["board_sha256"] == sha(OUT / "ornament-lights.png")
    for name in ("Quality", BUNDLED, S2):
        assert lights["receipts"][name]["checkpoint_sha256"] == runs[name]["checkpoint_sha256"]


def test_reject_mismatched_inputs(tmp_path):
    roi = {"sensor_xywh": [1, 2, 80, 10]}
    noise = {"shot": 0.001, "read": 1e-6}
    case = {**roi, "noise": noise, "display_ev": 2}
    for changed in ({"noise": {}}, {"sensor_xywh": [0, 2, 80, 10]}, {"display_ev": 0}):
        with pytest.raises(ValueError, match="Mismatched"):
            check_case(case | changed, case, roi, noise)
    path = tmp_path / "example.png"
    image = Image.new("RGB", (80, 10), "red")
    make_board(path, [("case", "test", [0, 0, 80, 10], {"model": image})])
    with pytest.raises(ValueError, match="SHA256"):
        read_panel(path, "0" * 64)
    with pytest.raises(ValueError, match="dimensions"):
        make_board(path, [("case", "test", [0, 0, 80, 11], {"model": image})])
