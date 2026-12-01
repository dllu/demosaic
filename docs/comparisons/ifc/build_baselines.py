"""Rebuild the two external baselines for the fixed Guangzhou IFC crops."""

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import rawpy
import torch

from demosaic.cfa import color_indices
from demosaic.inference import restore_tiled
from demosaic.io import read_raw
from demosaic.precision import ieee_fp32
from demosaic.reference import load_rawnind, publisher_input_scale
from scripts.fetch_rawnind import FILES, REVISION, VARIANTS
from scripts.fixed_qualitative import (
    CACHE,
    REGISTRY,
    checked,
    display,
    ifc_sky_texture,
    load_json,
    native_crop,
    sha,
    write_json,
)

from ..build import read_pfm

XMP = Path(__file__).with_name("darktable.xmp")
# Native portrait pixels inside the two registered regions.
CROPS = {"helipad": [0, 0, 256, 256], "open-sky-east": [128, 128, 256, 256]}


def export_darktable(cli, source, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    for name in ("config", "cache", "dumps", "tmp"):
        (scratch / name).mkdir()
    raf = scratch / "ifc.raf"
    shutil.copyfile(source, raf)
    version = subprocess.check_output([cli, "--version"], text=True).splitlines()[0]
    command = [
        cli,
        raf,
        XMP,
        scratch / "export.jpg",
        "--apply-custom-presets",
        "false",
        "--core",
        "--disable-opencl",
        "--configdir",
        scratch / "config",
        "--cachedir",
        scratch / "cache",
        "--tmpdir",
        scratch / "tmp",
        "--dumpdir",
        scratch / "dumps",
        "--dump-pipe",
        "demosaic,denoiseprofile",
        "--conf",
        "write_sidecar_files=never",
    ]
    with (scratch / "darktable.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    dumps = scratch / "dumps/export"
    (bayer,) = dumps.glob("*demosaic_cpu_in_M.pfm")
    (rgb,) = dumps.glob("*denoiseprofile_cpu_out_C.pfm")
    return (
        read_pfm(bayer, 1),
        read_pfm(rgb, 3),
        {
            "version": version,
            "xmp_sha256": sha(XMP),
            "bayer_dump_sha256": sha(bayer),
            "denoised_dump_sha256": sha(rgb),
            "sensor_to_active_xy": [-8, -5],
            "white_point": 16383,
        },
    )


def darktable_crop(sensor_codes, roi, mosaic, denoised, meta):
    x, y, w, h = roi
    active = np.s_[y - 5 : y - 5 + h, x - 8 : x - 8 + w]
    wb = np.array(meta.white_balance, dtype="float32")
    black = np.array(meta.black_levels)
    # Reverse darktable's as-shot gains and sensor normalization. The codes
    # must match at *every* physical site, including highlights and shadows.
    decoded = mosaic[active].copy()
    for phase, color in enumerate((0, 1, 1, 2)):
        dy, dx = divmod(phase, 2)
        values = decoded[dy::2, dx::2]
        values /= wb[color]
        values *= 16383 - black[phase]
        values += black[phase]
    np.testing.assert_array_equal(decoded.round(), sensor_codes[y : y + h, x : x + w])
    # Convert the denoised linear RGB from RawSpeed white to LibRaw white.
    # Two physical green phases share one channel after demosaicing.
    ratio = (16383 - black) / (np.array(meta.white_levels) - black)
    gains = np.array([ratio[0], ratio[1:3].mean(), ratio[3]], dtype="float32") / wb
    return torch.from_numpy((denoised[active] * gains).transpose(2, 0, 1).copy())


@torch.inference_mode()
def build(args):
    suite = load_json(REGISTRY)
    scene = suite["scenes"]["ifc"]
    source = suite["sources"][scene["input"]]
    raf = checked(CACHE / "sources" / Path(source["path"]).name, source["sha256"])
    weights = checked(args.rawnind / "utnet2-bayer.pt", VARIANTS["preupsample"][1])
    code = checked(args.rawnind / "raw_denoiser.py", FILES[1][2])
    raw, meta = read_raw(raf)
    if (meta.pattern, meta.iso, meta.flip) != ("RGGB", 2500, 5):
        raise ValueError("Unexpected IFC sensor metadata")
    mosaic, denoised, dt = export_darktable(args.darktable_cli, raf, args.scratch.resolve())
    scale = publisher_input_scale(meta.white_levels, meta.black_levels, meta.adc_white_level)
    model = load_rawnind(args.rawnind, gain_mode="cfa-channel", input_scale=scale)
    manifest = {
        "raw_sha256": source["sha256"],
        "display_ev": scene["display_ev"],
        "rotation_ccw": scene["rotation_ccw"],
        "white_balance": meta.white_balance,
        "camera_to_srgb": meta.camera_to_srgb,
        "libraw_white_levels": meta.white_levels,
        "black_levels": meta.black_levels,
        "darktable": dt,
        "rawnind": {
            "revision": REVISION,
            "checkpoint_sha256": sha(weights),
            "source_sha256": sha(code),
            "gain_mode": "cfa-channel",
            "input_scale": scale,
            "clip_input": False,
            "tile": 512,
            "overlap": 64,
            "batch_size": 4,
            "precision": "CPU IEEE FP32",
        },
        "regions": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    with rawpy.imread(str(raf)) as sensor, ieee_fp32():
        for name, crop in CROPS.items():
            roi = scene["regions"][name]["sensor_xywh"]
            classical = darktable_crop(sensor.raw_image_visible, roi, mosaic, denoised, meta)
            neural, stats = restore_tiled(
                model,
                raw,
                color_indices(meta.pattern),
                tile=512,
                overlap=64,
                batch_size=4,
                device="cpu",
                precision="float32",
                amp=False,
                roi=roi,
                wb=meta.white_balance,
                matrix=meta.camera_to_srgb,
                **suite["profiles"]["iso2500"],
            )
            panels = {}
            for method, rgb in (("darktable", classical), ("rawnind", neural)):
                views = {
                    method: display(
                        rgb,
                        meta.white_balance,
                        meta.camera_to_srgb,
                        scene["display_ev"],
                        scene["rotation_ccw"],
                    )
                }
                if name == "open-sky-east":
                    views[method + "-texture"] = ifc_sky_texture(np.rot90(rgb[1].numpy()) * 65535)
                for label, image in views.items():
                    path = args.output / f"{name}-{label}.png"
                    native_crop(image, crop).save(path)
                    panels[label] = {"file": path.name, "sha256": sha(path)}
            manifest["regions"][name] = {
                "sensor_xywh": roi,
                "display_crop_xywh": crop,
                "matched_bayer_sites": roi[2] * roi[3],
                "rawnind_tiles_evaluated": stats["tiles"],
                "full_grid_tiles": stats["sensor_roi"]["full_grid_tiles"],
                "panels": panels,
            }
    write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darktable-cli", default="darktable-cli")
    parser.add_argument("--rawnind", required=True, type=Path)
    parser.add_argument(
        "--scratch", required=True, type=Path, help="Fresh directory for the full darktable export"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh directory for native reference crops"
    )
    build(parser.parse_args())
