"""Build the two cab crops and the rooftop and façade triplets from their original exports."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rawpy
import tifffile
import torch
from PIL import Image, ImageDraw

from demosaic.color import render
from demosaic.release_models import MODES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVIEW = ROOT / "docs/results/native-corpus-100k/step100000-grain1472"


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def panel(board, column):
    left = 8 + 168 * column
    return board.crop((left, 24, left + 160, 184))


def board(filename, labels, rows):
    image = Image.new("RGB", (8 + 168 * len(labels), 28 + 168 * len(rows)), "#eef1f4")
    draw = ImageDraw.Draw(image)
    for i, label in enumerate(labels):
        draw.text((8 + 168 * i, 7), label, fill="#172132")
    for j, tiles in enumerate(rows):
        for i, tile in enumerate(tiles):
            assert tile.size == (160, 160)
            image.paste(tile, (8 + 168 * i, 28 + 168 * j))
    image.save(HERE / filename)


def read_pfm(path, channels):
    with path.open("rb") as stream:
        assert stream.readline().strip() == (b"PF" if channels == 3 else b"Pf")
        w, h = map(int, stream.readline().split())
        assert float(stream.readline()) == -1
        shape = (h, w, channels) if channels == 3 else (h, w)
        return np.memmap(path, "<f4", "r", offset=stream.tell(), shape=shape)[::-1]


def build(args):
    scene = read_json(ROOT / "configs/gfx-green-mesh-20231231.json")
    assert sha256(args.raf) == scene["sources"]["noisy"]["sha256"]
    meta = scene["raw_metadata"]
    wb = torch.tensor(meta["white_balance"])
    mat = torch.tensor(meta["camera_to_srgb"])

    def display(rgb, gain):
        chw = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).permute(2, 0, 1)
        srgb = render(chw[None] * gain, wb[None], mat[None])[0]
        return Image.fromarray((srgb * 255).round().byte().permute(1, 2, 0).numpy())

    exports = {}
    receipt = {
        "raw_sha256": sha256(args.raf),
        "exports": {},
        "regions": [],
        "darktable_xmp_sha256": sha256(HERE / "ochanomizu.xmp"),
    }
    for mode, path in (("fast", args.fast), ("quality", args.quality)):
        side = read_json(path.with_suffix(".json"))
        assert side["mode"] == mode and side["checkpoint_sha256"] == MODES[mode].sha256
        assert Path(side["input"]).name == Path(scene["sources"]["noisy"]["path"]).name
        assert side["shot"] == 0.00128 and np.isclose(side["read"], 6.5536e-6, atol=0)
        pixels = tifffile.memmap(path, mode="r")
        assert pixels.shape == (8746, 11662, 3) and pixels.dtype == np.uint16
        exports[mode] = pixels, side["linear_headroom"]
        receipt["exports"][mode] = {
            k: side[k]
            for k in (
                "checkpoint_sha256",
                "linear_headroom",
                "noise_method",
                "shot",
                "read",
                "tile",
                "overlap",
                "batch_size",
                "compute_precision",
                "end_to_end_seconds",
            )
        }
        receipt["exports"][mode]["tiff_sha256"] = sha256(path)

    dt_in = read_pfm(args.bayer_dump, 1)
    dt_rgb = read_pfm(args.denoised_dump, 3)
    assert dt_in.shape == dt_rgb.shape[:2] == (8736, 11648)
    receipt["darktable_output_pfm_sha256"] = sha256(args.denoised_dump)
    raw_nind = np.load(args.rawnind, allow_pickle=False)[0].transpose(1, 2, 0)
    receipt["rawnind_prediction_sha256"] = sha256(args.rawnind)
    real = {r["id"]: r for r in read_json(REVIEW / "native.json")["real"]}
    rows = []
    with rawpy.imread(str(args.raf)) as raf:
        for region in scene["regions"]:
            name = region["name"]
            x, y, w, h = region["noisy_raw_xywh"]
            rx, ry, _, _ = region["ROI_xywh"]
            record = read_json(
                ROOT
                / "docs/images/gfx-green-mesh-20231231-v1"
                / f"RawNIND-preup-{name.rsplit('-', 1)[1]}.json"
            )
            assert receipt["rawnind_prediction_sha256"] == record["method"]["prediction"]["sha256"]
            prediction = raw_nind[ry : ry + h, rx : rx + w]
            original = Image.open(ROOT / "docs/images/gfx-green-mesh-20231231-v1" / record["image"])
            np.testing.assert_array_equal(display(prediction, 4), panel(original, 1))
            # RawSpeed and LibRaw expose different margins. Check every noisy CFA value
            # after black subtraction and white balance, independently of the algorithms.
            expected = raf.raw_image_visible[y : y + h, x : x + w].astype(np.float32)
            for j in (0, 1):
                for i in (0, 1):
                    k = ((y + j) % 2) * 2 + (x + i) % 2
                    black = meta["black_levels"][k]
                    v = expected[j::2, i::2]
                    v -= black
                    v /= meta["white_levels"][k] - black
                    v *= meta["white_balance"][(0, 1, 1, 2)[k]]
            dt_region = np.s_[y - 5 : y - 5 + h, x - 8 : x - 8 + w]
            np.testing.assert_array_equal(dt_in[dt_region], expected)
            # Darktable's pre-colorin output already includes as-shot white balance.
            classical = display(dt_rgb[dt_region] / wb.numpy(), 16)
            models = [
                display(p[y : y + h, x : x + w].astype(np.float32) * (scale / 65535), 16)
                for p, scale in exports.values()
            ]
            review = real[f"mesh-nominal-{name}"]
            ref_path = REVIEW / "images" / Path(review["board"]["path"]).name
            assert sha256(ref_path) == review["board"]["sha256"]
            ref = panel(Image.open(ref_path), review["panels"].index("ISO100 AHD reference"))
            rows.append([classical, display(prediction, 16), *models, ref])
            receipt["regions"].append(
                {
                    "name": name,
                    "sensor": [x, y, w, h],
                    "darktable": [x - 8, y - 5, w, h],
                    "iso100": region["reference_raw_xywh"],
                    "iso100_board_sha256": sha256(ref_path),
                }
            )
    board(
        "ochanomizu.png",
        ["AMaZE + wavelets", "RawNIND", "Fast", "Quality", "ISO 100 reference"],
        rows,
    )
    rows = []
    for case in read_json(REVIEW / "sheet.json")["rows"][:2]:
        path = REVIEW / "images" / Path(case["triplet"]["path"]).name
        assert sha256(path) == case["triplet"]["sha256"]
        rows.append([panel(Image.open(path), col) for col in range(3)])
    board("exact-targets.png", ["Noisy Bayer (Malvar)", "Fast", "Clean target"], rows)
    receipt["images"] = {
        name: sha256(HERE / name) for name in ("exact-targets.png", "ochanomizu.png")
    }
    (HERE / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raf", "fast", "quality", "rawnind", "bayer-dump", "denoised-dump"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())
