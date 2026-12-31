"""Cache frozen comparison media and replay native crops with the public inference policy."""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from demosaic.cfa import color_indices, malvar, pack, unpack
from demosaic.color import render
from demosaic.inference import restore_tiled
from demosaic.io import read_raw
from demosaic.release_models import MODES, checkpoint_path, mode_digest
from demosaic.restore import load_mode, prepare_spectral_engine, spectral_engine_receipt

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/fixed-qualitative.json"
CACHE = ROOT / ".cache/fixed-qualitative"
Image.MAX_IMAGE_PIXELS = 150_000_000  # Full GFX100S camera JPEGs.


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA256 mismatch for {path}")
    return path


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def build_sheet(path):
    """Rebuild the original full sensor canvas, including the other tiles' context."""
    from demosaic.scene_data import SceneRecipe, observe_scene

    rows = load_json(ROOT / "docs/results/fast-scene-102-v1/sheet.json")["rows"]
    patches = []
    for row in rows:
        source = checked(Path(row["source"]["path"]), row["source"]["sha256"])
        x, y, w, h = row["canvas"]
        rgb = np.load(source, mmap_mode="r")[y : y + h, x : x + w].astype("float32") / 65535
        obs = observe_scene(torch.from_numpy(rgb).permute(2, 0, 1), SceneRecipe(**row["recipe"]))
        patches.append(unpack(obs.packed[None])[0, 0].numpy())
    sheet = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(8746, 11662))
    for row, y in enumerate(range(0, sheet.shape[0], 768)):
        for col, x in enumerate(range(0, sheet.shape[1], 768)):
            tile = sheet[y : y + 768, x : x + 768]
            tile[:] = patches[(7 * row + col) % len(patches)][: tile.shape[0], : tile.shape[1]]
    sheet.flush()


def sources(registry, directory=None):
    directory = directory.resolve() if directory else None
    dest = CACHE / "sources"
    dest.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, item in registry["sources"].items():
        previous = ROOT / item["path"]
        target = dest / previous.name
        if not target.exists():
            source = previous
            if not source.exists() and directory:
                source = directory / previous.name
            with tempfile.TemporaryDirectory(dir=dest) as staging:
                local = Path(staging) / previous.name
                if key == "commons-sheet" and not source.exists():
                    build_sheet(local)
                else:
                    if not source.is_file():
                        raise FileNotFoundError(
                            f"Missing {key}: supply {previous.name} with --source-dir"
                        )
                    shutil.copyfile(source, local)
                checked(local, item["sha256"]).replace(target)
        paths[key] = checked(target, item["sha256"])
    return paths


def native_crop(image, xywh):
    x, y, w, h = xywh
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > image.width or y + h > image.height:
        raise ValueError(f"Crop {xywh} outside {image.size}")
    return image.crop((x, y, x + w, y + h))


def display(rgb, wb, matrix, ev, rotation=0):
    image = render(
        rgb[None] * 2**ev,
        torch.as_tensor(wb).reshape(1, 3),
        torch.as_tensor(matrix).reshape(1, 3, 3),
    )[0]
    if rotation:
        image = image.rot90(rotation // 90, (1, 2))
    return Image.fromarray(image.mul(255).round().byte().permute(1, 2, 0).numpy())


def ifc_sky_texture(green_dn16):
    """Magnify signed sky texture with one display curve across all methods."""
    from scipy.ndimage import gaussian_filter

    residual = green_dn16 - gaussian_filter(green_dn16, 12)
    view = 0.5 + 0.5 * np.arcsinh(residual / 2) / np.arcsinh(96 / 2)
    return Image.fromarray((255 * view.clip(0, 1)).round().astype("uint8"))


def bayer_crop(raw, region, wb, pattern):
    x, y, w, h = region
    # Include a phase-aligned interpolation border on all sides.
    left, top = max(0, (x - 6) // 2 * 2), max(0, (y - 6) // 2 * 2)
    right, bottom = (
        min(raw.shape[1] // 2 * 2, (x + w + 7) // 2 * 2),
        min(raw.shape[0] // 2 * 2, (y + h + 7) // 2 * 2),
    )
    patch = torch.from_numpy(raw[top:bottom, left:right].copy())
    rgb = malvar(pack(patch[None, None]), color_indices(pattern), torch.tensor(wb)[None])[0]
    return rgb[:, y - top : y - top + h, x - left : x - left + w]


def references(registry, paths, out):
    """Extract immutable noisy, exact-target, independent and published baseline crops."""
    boards = {}
    for key, item in registry["boards"].items():
        with Image.open(checked(ROOT / item["path"], item["sha256"])) as image:
            boards[key] = image.convert("RGB")
    saved = {}
    for scene_name, scene in registry["scenes"].items():
        raw, meta = (
            read_raw(paths[scene["input"]])
            if any(not region["panels"] for region in scene["regions"].values())
            else (None, None)
        )
        for name, region in scene["regions"].items():
            folder = out / scene_name / name
            folder.mkdir(parents=True)
            _, _, w, h = region.get("portrait_xywh", region["sensor_xywh"])
            crops = {
                label: native_crop(boards[board], (x, y, w, h))
                for label, (board, x, y) in region["panels"].items()
            }
            if raw is not None:
                rgb = bayer_crop(raw, region["sensor_xywh"], meta.white_balance, meta.pattern)
                crops["noisy"] = display(
                    rgb,
                    meta.white_balance,
                    meta.camera_to_srgb,
                    scene["display_ev"],
                    scene.get("rotation_ccw", 0),
                )
            if "camera_jpeg" in region:
                ref = region["camera_jpeg"]
                with Image.open(paths[ref["source"]]) as original:
                    crops["camera-jpeg"] = native_crop(
                        ImageOps.exif_transpose(original), ref["xywh"]
                    )
            for label, image in crops.items():
                filename = folder / f"{label}.png"
                image.save(filename)
                saved[str(filename.relative_to(out))] = sha(filename)
    return saved


def fixed_references(registry, paths):
    directory = CACHE / "references" / sha(REGISTRY)
    directory.parent.mkdir(exist_ok=True)
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            output = Path(staging) / "references"
            saved = references(registry, paths, output)
            write_json(output / "hashes.json", saved)
            if not directory.exists():
                output.rename(directory)
    hashes = load_json(directory / "hashes.json")
    for file, digest in hashes.items():
        checked(directory / file, digest)
    return directory


def observation(scene, path, *, with_metadata=False):
    if path.suffix == ".npz":
        with np.load(path) as data:
            return (
                unpack(torch.from_numpy(data["packed"]))[0, 0],
                torch.from_numpy(data["colors"]).flatten(),
                data["wb"].reshape(3),
                data["matrix"].reshape(3, 3),
            ) + ((None,) if with_metadata else ())
    if path.suffix == ".npy":
        recipe = scene["camera_recipe"]
        return (
            torch.from_numpy(np.load(path, mmap_mode="c")),
            color_indices(recipe["pattern"]),
            recipe["wb"],
            torch.linalg.inv(torch.tensor(recipe["camera_inverse"])),
        ) + ((None,) if with_metadata else ())
    raw, meta = read_raw(path)
    return (raw, color_indices(meta.pattern), meta.white_balance, meta.camera_to_srgb) + (
        (meta,) if with_metadata else ()
    )


def run(registry, paths, refs, args, output):
    direct = args.mode == "direct-ca"
    spectral = args.mode == "spectral-ca"
    path = args.checkpoint or checkpoint_path(args.mode)
    unified = args.mode in ("unified", "quality2")
    digest = sha(path) if args.checkpoint else mode_digest(args.mode)
    model, state, policy = load_mode(args.mode, path, digest)
    naf_engine = getattr(args, "unified_engine_dir", None)
    deep_fp8 = getattr(args, "deep_fp8", False)
    pool128 = getattr(args, "pool128", False)
    if pool128:
        if naf_engine or args.mode != "unified" or not args.checkpoint:
            raise ValueError("Pool intervention requires an eager unified checkpoint")
        from nafnet_refinement import widen_pool

        widen_pool(model)
    if deep_fp8 and (args.mode != "unified" or not naf_engine or not args.checkpoint):
        raise ValueError("Expected a checkpoint-bound FP8 benchmark")
    no_spectrum = getattr(args, "no_native_spectrum", False)
    gate = getattr(args, "native_color_gate", None)
    if gate:
        if no_spectrum or not hasattr(model, "use_spectrum"):
            raise ValueError("The color-gate intervention requires active native measurements")
        model.color_gate = gate
    if no_spectrum and not hasattr(model, "use_spectrum"):
        raise ValueError("The checkpoint has no native spectral features to ablate")
    if no_spectrum:
        model.use_spectrum = False
    if naf_engine:
        from demosaic.naf_engine import load_naf_engine

        naf_digest = load_naf_engine(naf_engine, model, state, policy, fp8_benchmark=deep_fp8)
    if grid := getattr(args, "native_grid", None):
        if not unified or naf_engine:
            raise ValueError("The explicit eager sensor grid requires unified PyTorch inference")
        tile, overlap = grid
        if tile < 128 or tile % 64 or overlap < 0 or overlap % 2 or overlap * 2 >= tile:
            raise ValueError("Invalid eager sensor tile or overlap")
        policy.update(tile=tile, overlap=overlap, batch_size=1)
    engine_dir = getattr(args, "spectral_engine_dir", None)
    if engine_dir:
        prepare_spectral_engine(model, state, policy, engine_dir)
    import demosaic

    package = Path(demosaic.__file__).parent
    files = (
        "inference.py",
        "restore.py",
        "flat_shading.py",
        "highlights.py",
        "residual_grain.py",
        "trt_inference.py",
        "drunet_cuda.py",
        "projection_cuda.py",
    )
    component = None
    component_sha = None
    if args.joint_ca:
        from demosaic.ca_edges import refine_profile, restore_joint_ca
        from demosaic.lateral_ca import RadialCA

        files += (
            "ca_edges.py",
            "ca_material.py",
            "lateral_ca.py",
            "ca_network.py",
            "ca_component.py",
        )
        from demosaic.ca_component import load_component

        component, component_sha = load_component(args.ca_weights, policy["device"])
    restore = restore_joint_ca if args.joint_ca else restore_tiled
    if direct:
        from demosaic.ca_direct import capture_field, restore_direct

        files = ("ca_direct.py", "ca_network.py", "lateral_ca.py", "ca_edges.py", "restore.py")
        restore = restore_direct
    if unified:
        from demosaic.unified_inference import camera_blur, observation_prior

        files = (
            "unified_gat.py",
            "unified_inference.py",
            "bayer_geometry.py",
            "inference.py",
            "optical_calibration.py",
            "lateral_ca.py",
        )
        if getattr(model, "sensor_frame_geometry", False):
            files += ("unified_frame.py", "frame_geometry.py", "pretrained_rgb.py", "cfa.py")
        if type(model).__name__ in ("SensorNAF", "PackedSensorNAF"):
            files += ("unified_naf.py", "native_spectrum.py", "sensor_optics.py")
        if getattr(model, "detector_prox", None) is not None:
            files += ("detector_prox.py",)
        if getattr(model, "noise_anchor", None) is not None:
            files += ("noise_anchor.py",)
        from demosaic.unified_backbone import NativeSensorBackbone

        if isinstance(model, NativeSensorBackbone):
            if hasattr(model, "optical_head"):
                files += ("native_optical.py",)
            if hasattr(model, "likelihood"):
                files += ("native_detail.py", "read_likelihood.py")
            if hasattr(model, "directional_head"):
                files += ("directional_nafnet.py", "sensor_optics.py")
            files += ("unified_backbone.py", "backbones/restormer.py", "backbones/native_nafnet.py", "backbones/native_nafx.py",
                      "unified_radiometry.py", "unified_frame.py", "noiseless_optics.py", "cfa.py")
            if getattr(model, "custom_native_trunk", False):
                files += ("backbones/native_warm.py",)
        if type(model).__name__ == "CameraStemGAT":
            files += ("unified_camera_stem.py", "native_spectrum.py", "unified_radiometry.py")
        if type(model).__name__ == "NativeFrameGAT":
            files += ("unified_native_frame.py", "native_spectrum.py")
        if type(model).__name__ == "PackedSensorNAF":
            files += ("unified_packed_naf.py",)
        if getattr(model, "spectral_coordinates", None) is not None:
            files += ("spectral_coordinates.py", "spectral_ca.py", "spectral_support.py")
        if getattr(model, "guided_rectification", None) or getattr(
            model, "spectral_coordinates", None
        ) is not None:
            files += ("sensor_optics.py",)
        if getattr(model, "read_likelihood", None) is not None:
            files += ("read_likelihood.py",)
        if getattr(model, "project_noiseless", False):
            files += ("noiseless_optics.py",)
        if getattr(getattr(model, "backbone", None), "optical_conditioning", None) is not None:
            files += ("optical_conditioning.py",)
        if args.mode == "quality2" or getattr(args, "ca_prior", "auto") in (
            "refined", "validated", "decentered"
        ):
            files += ("radial_registration.py", "formats.py")
    if spectral:
        from demosaic.ca_direct import capture_field

        files += (
            "spectral_ca.py",
            "ca_direct.py",
            "ca_edges.py",
            "lateral_ca.py",
            "bayer_geometry.py",
        )
        if getattr(model, "optical_readout", None) is not None:
            files += ("sensor_optics.py",)
        if getattr(args, "calibrated_optics", False):
            if model.optical_readout is None:
                raise ValueError("Calibrated optics requires the optical checkpoint")
            files += ("optical_calibration.py",)
        if model.measurements.support is not None:
            files += ("spectral_support.py",)
        if model.direct_inverse is not None:
            files += ("ca_network.py",)
    report = {
        "joint_ca": args.joint_ca or direct or spectral or unified,
        "component_sha256": component_sha,
        "mode": args.mode,
        "checkpoint_sha256": state["loaded_sha256"],
        **({"research_fp8": True} if deep_fp8 else {}),
        **({"pooling": [128, 32], "pool_script_sha256": sha(Path(__file__).with_name("nafnet_refinement.py"))} if pool128 else {}),
        **({"read_likelihood": state["read_likelihood"]} if "read_likelihood" in state else {}),
        "policy": policy,
        "implementation_sha256": {k: sha(package / k) for k in files},
        "renderer_sha256": sha(Path(__file__)),
        "registry_sha256": sha(REGISTRY),
        "references_sha256": sha(refs / "hashes.json"),
        "cases": {},
    }
    for scene_name, scene in registry["scenes"].items():
        raw, colors, wb, matrix, detector = observation(
            scene, paths[scene["input"]], with_metadata=True
        )
        if getattr(model, "calibrated_detector", False) or getattr(model, "sensor_frame_geometry", False):
            from demosaic.unified_inference import detector_cutoffs

            cutoffs = detector_cutoffs(detector)
            model.saturation_cutoff = cutoffs
        optics = {}
        metadata_fit = None
        if args.joint_ca:
            sensor_path = paths[scene["input"]]
            has_profile = sensor_path.suffix.lower() == ".raf"
            calib = (
                RadialCA.from_raf(sensor_path) if has_profile else RadialCA((0, 1), (0, 0), (0, 0))
            )
        for profile in scene["profiles"]:
            noise = registry["profiles"][profile]
            if args.joint_ca:
                field = calib
                if has_profile:
                    pattern = "".join("RGB"[c] for c in colors.tolist())
                    field, metadata_fit = refine_profile(np.asarray(raw), pattern, calib, **noise)
                optics = {"profile": field, "component": component, "calibrate_residual": False}
            if unified:
                sensor_path = paths[scene["input"]]
                requested = getattr(args, "ca_prior", "auto")
                is_camera = sensor_path.suffix.lower() in (".raf", ".dng", ".arw")
                pattern = "".join("RGB"[c] for c in colors.tolist())
                field, calibration = observation_prior(
                    sensor_path, raw, pattern, **noise,
                    policy="auto" if requested in ("refined", "validated", "decentered") and not is_camera else requested,
                    camera=is_camera, device=policy["device"], quality2=args.mode == "quality2",
                )
                model.optical_sigma, calibration["blur"] = camera_blur(
                    sensor_path, camera=sensor_path.suffix.lower() in (".raf", ".dng", ".arw")
                )
                if getattr(model, "calibrated_detector", False) or getattr(model, "sensor_frame_geometry", False):
                    calibration["saturation_cutoffs_per_phase"] = model.saturation_cutoff
                optics = {"lens_profile": field}
            if direct or spectral:
                sensor_path = paths[scene["input"]]
                pattern = "".join("RGB"[c] for c in colors.tolist())
                field, calibration = capture_field(
                    sensor_path, raw, pattern, **noise, camera=sensor_path.suffix.lower() == ".raf"
                )
                if getattr(args, "calibrated_optics", False):
                    from demosaic.optical_calibration import capture_calibration

                    model.calibrated_optics = sensor_path.suffix.lower() == ".raf"
                    model.optical_sigma = None
                    if model.calibrated_optics:
                        field, extra = capture_calibration(
                            sensor_path, np.asarray(raw), pattern, **noise, standard=field
                        )
                        model.optical_sigma = extra["diffraction_sigma_rgb_pixels"]
                        calibration["optical_calibration"] = extra
                optics = {"lens_profile" if spectral else "profile": field}
            for name, region in scene["regions"].items():
                folder = output / scene_name / profile / name
                folder.mkdir(parents=True)
                rgb, stats = restore(
                    model,
                    raw,
                    colors,
                    wb=wb,
                    matrix=matrix,
                    roi=region["sensor_xywh"],
                    **noise,
                    **optics,
                    **policy,
                )
                image = display(rgb, wb, matrix, scene["display_ev"], scene.get("rotation_ccw", 0))
                image.save(folder / "restored.png")
                np.save(folder / "linear.npy", rgb.numpy())
                record = {
                    "sensor_xywh": region["sensor_xywh"],
                    "display_ev": scene["display_ev"],
                    "noise": noise,
                    "png_sha256": sha(folder / "restored.png"),
                    "sensor_chw_sha256": sha(folder / "linear.npy"),
                }
                if args.joint_ca:
                    record["joint_ca"] = stats["joint_ca"]
                    record["joint_ca"]["residual_fit"] = metadata_fit
                if direct:
                    record["joint_ca"] = {**stats["joint_ca"], **calibration}
                if unified:
                    record["joint_ca"] = {"method": "unified-gat", **calibration}
                    if "blind_radial_coefficients" in stats:
                        record["joint_ca"]["blind_radial_coefficients"] = stats[
                            "blind_radial_coefficients"
                        ]
                if spectral:
                    record["joint_ca"] = {
                        "profile": vars(field),
                        **calibration,
                        "backbone_sha256": MODES["quality"].sha256,
                    }
                if offset := region.get("shift_sensor_columns"):
                    x, y, w, h = region["sensor_xywh"]
                    shifted_raw = raw if args.joint_ca else raw[:, offset:]
                    shifted_x = x if args.joint_ca else x - offset
                    shifted_optics = dict(optics, prior_grid_shift=offset) if args.joint_ca else {}
                    if spectral or unified:
                        shifted_optics = dict(
                            optics, lens_sensor_shape=raw.shape, lens_grid_origin=(offset, 0)
                        )
                    if direct:
                        shifted_raw, shifted_x = raw, x
                        shifted_optics = dict(optics, grid_shift=offset)
                    shifted, _ = restore(
                        model,
                        shifted_raw,
                        colors,
                        wb=wb,
                        matrix=matrix,
                        roi=(shifted_x, y, w, h),
                        **shifted_optics,
                        **noise,
                        **policy,
                    )
                    np.save(folder / "shifted.npy", shifted.numpy())
                    record["shifted_sensor_chw_sha256"] = sha(folder / "shifted.npy")
                target = refs / scene_name / name / "exact-target.png"
                if target.exists():
                    with Image.open(target) as gt:
                        mse = np.square(np.asarray(image, dtype=float) - np.array(gt)).mean()
                    record["srgb8_psnr_db"] = float(10 * np.log10(255**2 / mse)) if mse else None
                report["cases"][str(folder.relative_to(output))] = record
        print(f"Rendered {scene_name}", flush=True)
    if engine_dir:
        report["spectral_backbone_engine"] = spectral_engine_receipt(model)
    if no_spectrum:
        report["intervention"] = "Zero both native spectral bands and their spatial support"
    if gate:
        report["intervention"] = "Replace the native color cross-spectrum gate"
        report["color_gate"] = gate
    if naf_engine:
        report["unified_neural_engine"] = {"sha256": naf_digest, "tiles": model.neural_engine.tiles}
        if getattr(model.neural_engine, "plans", None):
            report["unified_neural_engine"]["unit"] = "hidden patches within sensor tiles"
    write_json(output / "receipt.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cache", "render"))
    parser.add_argument(
        "--source-dir", type=Path, help="Optional flat directory of missing source files"
    )
    parser.add_argument(
        "--mode", choices=(*MODES, "direct-ca", "spectral-ca", "unified", "quality2"), default="fast"
    )
    parser.add_argument(
        "--ca-prior", choices=("auto", "blind", "embedded", "refined", "validated", "decentered"), default="auto",
        help="Use refined to compare unified weights with the full-frame geometric baseline's RAF calibration",
    )
    parser.add_argument("--joint-ca", action="store_true")
    parser.add_argument("--calibrated-optics", action="store_true")
    parser.add_argument("--ca-weights", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate another compatible endpoint")
    parser.add_argument(
        "--scene", action="append", help="Render each named standing scene at every registered profile and ROI"
    )
    parser.add_argument(
        "--spectral-engine-dir", type=Path, help="Cache for a Spectral CA TensorRT replay"
    )
    parser.add_argument("--unified-engine-dir", type=Path, help="Checkpoint-bound native sensor TensorRT engine")
    parser.add_argument("--deep-fp8", action="store_true", help="Experimental FP8 benchmark")
    parser.add_argument("--pool128", action="store_true", help="Replay the 28-block model with 128/32 pooling")
    parser.add_argument("--native-grid", type=int, nargs=2, metavar=("TILE", "OVERLAP"),
                        help="Replay unified eager inference on a specific single-image sensor tile grid")
    parser.add_argument("--native-color-gate", choices=("positive", "green-consensus"), help="Test one color-coherence gate at fixed weights")
    parser.add_argument("--no-native-spectrum", action="store_true", help="Run a fixed-weight intervention on native spectral inputs")
    parser.add_argument("--label", help="Unique run directory in the cache")
    args = parser.parse_args()
    if args.ca_prior in ("refined", "validated", "decentered") and args.mode not in ("unified", "quality2"):
        parser.error("This CA prior requires --mode unified or quality2")
    if args.calibrated_optics and args.mode != "spectral-ca":
        parser.error("--calibrated-optics requires --mode spectral-ca")
    if args.spectral_engine_dir and args.mode != "spectral-ca":
        parser.error("--spectral-engine-dir requires --mode spectral-ca")
    if (args.joint_ca and args.mode != "quality") or (args.ca_weights and not args.joint_ca):
        parser.error("Use --mode quality --joint-ca with a CA component")
    torch.set_num_threads(4)
    registry = load_json(REGISTRY)
    if args.scene and (args.action != "render" or set(args.scene) - registry["scenes"].keys()):
        parser.error("--scene requires render and registered scene names")
    paths = sources(registry, args.source_dir)
    refs = fixed_references(registry, paths)
    print(f"Verified {len(paths)} inputs. Reference crops: {refs}", flush=True)
    if args.action == "render":
        if not args.label or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.label):
            parser.error("render requires --label with a simple directory name")
        directory = CACHE / "runs" / args.label
        directory.parent.mkdir(exist_ok=True)
        if directory.exists():
            parser.error(f"Run already exists: {directory}")
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging, torch.inference_mode():
            output = Path(staging) / "run"
            output.mkdir()
            if args.scene:
                registry = {**registry, "scenes": {k: registry["scenes"][k] for k in dict.fromkeys(args.scene)}}
            run(registry, paths, refs, args, output)
            os.rename(output, directory)
        print(directory)


if __name__ == "__main__":
    main()
