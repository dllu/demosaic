"""Compare calibrated restoration across the fixed sign regions and native JPEG."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
ENDPOINTS = {
    "circular-pupil-576": "Circular-pupil parent",
    "psf-initialized-32000": "32k PSF decoder",
    "cfa-joint-6000": "Four Bayer patterns",
    "cfa-rank4-static": "Rank-four transfer",
    "channel-student-512": "Narrow decoder",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def native(source):
    path = Path(source["path"])
    assert digest(path) == source["sha256"]
    image = Image.open(path).convert("RGB")
    if source["crop"]:
        image = image.crop(source["crop"])
    assert image.size == (475, 244)
    return image


def main():
    control = RESULTS / "cfa-joint-6000" / "plaque-detail.json"
    controls = load(control)
    geometric = controls["detail"]["Quality + refined CA"]
    regions = controls["regions"]
    quality_label = "Quality + geometric CA"
    matches = {quality_label: geometric}
    camera_label = "Camera JPEG"
    hashes = {quality_label: digest(control)}
    images = {}
    for name, label in ENDPOINTS.items():
        path = RESULTS / name / "calibrated-plaque-camera.json"
        receipt = load(path)
        measures = receipt["subregions"]
        assert measures["regions"] == regions
        assert measures["jpeg_sha256"] == controls["jpeg_sha256"]
        assert measures["jpeg_registration_source_sha256"] == controls["jpeg_registration_source_sha256"]
        assert measures["bindings"][name + "_0"] == load(RESULTS / name / "checkpoint.json")["checkpoint_sha256"]
        matches[label] = measures["detail"][name + "_0"]
        hashes[label] = digest(path)
        inputs = receipt["inputs"]
        if not images:
            images[quality_label] = native(inputs[quality_label])
            camera = native(inputs["Straight-out-of-camera JPEG"])
        images[label] = native(inputs["Unified, calibrated CA and diffraction"])
    images[camera_label] = camera
    # Show one fixed window per region. All the boxes enter the numerical comparison.
    windows = {k: boxes[0] for k, boxes in regions.items()}
    windows["wreath"] = regions["wreath"][1]
    widths = {k: max(56, box[2]) for k, box in windows.items()}
    left, heading, row_height = 117, 20, 76
    board = Image.new("RGB", (left + sum(w + 4 for w in widths.values()), heading + len(images) * row_height), "#202124")
    draw = ImageDraw.Draw(board)
    x = left
    for region, width in widths.items():
        draw.text((x, 2), region, fill="white")
        x += width + 4
    for index, (label, frame) in enumerate(images.items()):
        y = heading + index * row_height
        draw.text((3, y + 14), label, fill="white")
        x = left
        for region, (rx, ry, w, h) in windows.items():
            board.paste(frame.crop((rx, ry, rx + w, ry + h)), (x, y))
            x += widths[region] + 4
    figure = OUT / "plaque-regions.png"
    board.save(figure)
    output = {
        "sensor_crop_xywh": controls["sensor_xywh"],
        "raw_display_ev": 2,
        "conditioning": controls["noise"],
        "matched_jpeg": controls["jpeg_sha256"],
        "regions_xywh": regions,
        "displayed_xywh": windows,
        "sources": hashes,
        "checkpoints": {label: load(RESULTS / name / "checkpoint.json")["checkpoint_sha256"] for name, label in ENDPOINTS.items()},
        "geometric_quality": controls["bindings"]["Quality + refined CA"]["checkpoint"],
        "metrics": matches,
        "board_sha256": digest(figure),
        "program_sha256": digest(Path(__file__)),
    }
    path = OUT / "plaque-regions.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
