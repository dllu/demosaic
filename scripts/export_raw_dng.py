"""Restore RAW/XMP pairs to native RGB16 DNGs and edited full-resolution JPEGs.

Run with PYTHONPATH=src after sourcing scripts/env.sh. Input globs may be quoted.
Source RAWs/sidecars are read-only; model caches follow scripts/env.sh.
"""

import argparse
import gc
import glob
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import torch

from demosaic.calibration import estimate_noise
from demosaic.cfa import color_indices
from demosaic.cli import configure_tensorrt, linear_headroom_arg
from demosaic.dng import (
    adapt_darktable_xmp,
    copy_capture_metadata,
    export_path,
    render_darktable_jpeg,
    write_dng,
)
from demosaic.hotpixels import repair_hot_pixels
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.io import read_raw
from demosaic.noise import Sensor
from demosaic.precision import cudnn_autotune


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_pairs(patterns, *, only_with_xmp=False):
    inputs = set()
    for pattern in patterns:
        matches = glob.glob(str(Path(pattern).expanduser()))
        if not matches:
            raise FileNotFoundError(f"No input matched {pattern}")
        inputs.update(Path(path).resolve() for path in matches)
    pairs = []
    for source in sorted(inputs):
        if not source.is_file():
            raise ValueError(f"Input is not a file: {source}")
        candidates = [Path(str(source) + suffix) for suffix in (".xmp", ".XMP")]
        candidates.extend(source.with_suffix(suffix) for suffix in (".xmp", ".XMP"))
        xmp = next((path for path in candidates if path.is_file()), None)
        if xmp is None:
            if only_with_xmp:
                continue
            raise FileNotFoundError(f"No XMP for {source}; use --only-with-xmp to filter")
        pairs.append((source, xmp.resolve()))
    if not pairs:
        raise ValueError("No RAW/XMP pairs selected")
    return pairs


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("checkpoint", type=Path)
    root.add_argument("inputs", nargs="+", help="RAW filenames or quoted glob patterns")
    root.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Explicitly authorize this export directory; originals remain read-only",
    )
    root.add_argument("--only-with-xmp", action="store_true")
    root.add_argument("--suffix", help="Filename suffix; defaults to the checkpoint stem")
    root.add_argument("--darktable-cli", default="darktable-cli")
    root.add_argument(
        "--partial-clipping",
        action="store_true",
        help="Estimate flat, partly clipped sensor channels from nearby Bayer samples",
    )
    root.add_argument(
        "--neutral-highlights",
        action="store_true",
        help="Reduce casts in jointly saturated white highlights for exposure edits",
    )
    root.add_argument(
        "--adc-detail",
        action="store_true",
        help="Transfer uncensored Bayer detail when explicitly using --shot 0 --read 0",
    )
    root.add_argument("--shot", type=float)
    root.add_argument("--read", type=float)
    root.add_argument("--tile", type=int, default=512)
    root.add_argument("--overlap", type=int, default=64)
    root.add_argument("--batch-size", type=int, default=4)
    root.add_argument(
        "--linear-headroom",
        type=linear_headroom_arg,
        default=1.0,
        metavar="SCALE|auto",
        help="Camera-linear value encoded as DNG white (auto fits each restored frame)",
    )
    root.add_argument(
        "--self-ensemble",
        choices=("none", "dihedral8"),
        default="none",
        help="Optional eight-view quality mode; eight model evaluations per tile",
    )
    root.add_argument(
        "--trt-adaptive-preview",
        action="store_true",
        help="Halve the DINO preview on FP16 batches with under 1% near-white samples per tile",
    )
    root.add_argument(
        "--trt-fp16-encoder",
        action="store_true",
        help="Use FP16 residual sums in the first hidden DRUNet encoder stage",
    )
    root.add_argument(
        "--tensorrt-cache", type=Path, help="Cache the optional FP16 DRUNet and DINO engines"
    )
    root.add_argument("--device", default="cuda")
    root.add_argument(
        "--precision",
        choices=("float32", "float16"),
        default="float32",
        help="Neural inference precision. CUDA float16 accelerates V120 export.",
    )
    root.add_argument(
        "--skip-clipped-context",
        action="store_true",
        help="Bypass DINO on heavily clipped positive-noise tiles",
    )
    root.add_argument(
        "--fused-vst", action="store_true", help="Fuse the CUDA table inverse with Triton"
    )
    root.add_argument("--cudnn-benchmark", action="store_true")
    root.add_argument(
        "--guard-highlights",
        action="store_true",
        help="With CUDA float16, use FP32 for tiles containing near-saturated samples",
    )
    root.add_argument("--jpeg-quality", type=int, default=97)
    root.add_argument("--overwrite", action="store_true")
    root.add_argument(
        "--hot-pixels",
        action="store_true",
        help="Repair isolated bright Bayer defects before model inference",
    )
    root.add_argument("--hot-pixel-sigma", type=float, default=6.0)
    root.add_argument("--hot-pixel-ratio", type=float, default=2.0)
    root.add_argument("--hot-pixel-min-delta", type=float, default=0.005)
    root.add_argument(
        "--hot-pixel-clusters",
        action="store_true",
        help="Also repair paired same-color defects; implies --hot-pixels",
    )
    return root


def run(args):
    if args.linear_headroom != "auto" and args.linear_headroom > 65535:
        raise ValueError("darktable RAW preparation supports linear headroom up to 65535")
    if args.guard_highlights and args.precision != "float16":
        raise ValueError("--guard-highlights requires --precision float16")
    if args.precision == "float16" and (
        torch.device(args.device).type != "cuda" or args.cudnn_benchmark
    ):
        raise ValueError("DNG float16 inference requires CUDA with cuDNN autotuning off")
    if (args.shot is None) != (args.read is None):
        raise ValueError("Supply both --shot and --read, or neither for input-only estimation")
    if args.shot is not None and not all(
        math.isfinite(x) and x >= 0 for x in (args.shot, args.read)
    ):
        raise ValueError("Noise coefficients must be finite and nonnegative")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("JPEG quality must be in [1,100]")
    if (args.hot_pixels or args.hot_pixel_clusters) and (
        not all(
            math.isfinite(value)
            for value in (args.hot_pixel_sigma, args.hot_pixel_ratio, args.hot_pixel_min_delta)
        )
        or args.hot_pixel_sigma <= 0
        or args.hot_pixel_ratio <= 1
        or args.hot_pixel_min_delta < 0
    ):
        raise ValueError("Invalid hot-pixel thresholds")
    if shutil.which(str(args.darktable_cli)) is None:
        raise FileNotFoundError(f"darktable-cli not found: {args.darktable_cli}")
    checkpoint_path = args.checkpoint.expanduser().resolve()
    suffix = args.suffix if args.suffix is not None else checkpoint_path.stem
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", suffix):
        raise ValueError(
            "Suffix must start with a letter/digit and contain only letters, digits, _, . or -"
        )
    pairs = select_pairs(args.inputs, only_with_xmp=args.only_with_xmp)
    output = args.output_dir.expanduser().resolve()
    jobs, destinations = [], set()
    protected = {checkpoint_path, *(source for source, _ in pairs), *(xmp for _, xmp in pairs)}
    for source, xmp in pairs:
        stem = source.stem + "-" + suffix
        dng, jpeg = output / (stem + ".dng"), output / (stem + ".jpg")
        sidecar = Path(str(dng) + ".xmp")
        adapt_darktable_xmp(xmp.read_bytes())  # Validate all histories before inference.
        for path in (dng, jpeg, sidecar):
            export_path(path, output_root=output, source=source, overwrite=args.overwrite)
            if path in destinations or path in protected:
                raise ValueError(f"Output collides with another output or input: {path}")
            destinations.add(path)
        jobs.append((source, xmp, dng, jpeg))
    manifest_path = export_path(
        output / f"export-{suffix}.json", output_root=output, overwrite=args.overwrite
    )
    if manifest_path in protected:
        raise ValueError("Manifest must not overwrite an input")
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "checkpoint": str(checkpoint_path),
        "precision": "IEEE FP32" if args.precision == "float32" else "CUDA FP16 autocast",
        "self_ensemble": args.self_ensemble,
        "noise_policy": "Explicit coefficients or ADC-floor-aware input-only Haar fit, nominal ISO fallback",
        "requested_linear_headroom": args.linear_headroom,
        "preview": "Original darktable edits; RAW preparation calibrated to DNG scale; RAW/profiled denoising disabled; sRGB JPEG 4:4:4",
        "completed": [],
    }
    with cudnn_autotune(args.device, enabled=args.cudnn_benchmark, precision=args.precision):
        model, checkpoint = load_checkpoint(checkpoint_path, args.device, tiled_inference=True)
        configure_tensorrt(args, model, checkpoint)
        if args.precision == "float32" and model.config.rgb_hidden_autocast:
            raise ValueError(
                "IEEE FP32 export requires a checkpoint without forced hidden autocast"
            )
        manifest["model_config"] = model.config.to_dict()
        manifest["checkpoint_sha256"] = checkpoint["loaded_sha256"]
        manifest["checkpoint_step"] = checkpoint.get("step")
        del checkpoint
        gc.collect()
        for source, xmp, dng, jpeg in jobs:
            print(f"Restoring {source.name}", flush=True)
            source_stat = source.stat()
            source_hash = digest(source)
            xmp_data = xmp.read_bytes()
            xmp_hash = hashlib.sha256(xmp_data).hexdigest()
            raw, metadata = read_raw(source)
            estimate = None
            if args.shot is None:
                estimate = estimate_noise(raw, metadata=metadata)
                shot, read = (
                    (estimate.shot, estimate.read)
                    if estimate.reliable
                    else Sensor(iso=metadata.iso or 100).coefficients()
                )
                noise_method = (
                    "input-only-Haar-NNLS-ADC-floor-v2"
                    if estimate.reliable
                    else "nominal-ISO-fallback"
                )
            else:
                shot, read, noise_method = args.shot, args.read, "explicit"
            hot_pixels = {"enabled": False}
            if args.hot_pixels or args.hot_pixel_clusters:
                raw, correction = repair_hot_pixels(
                    raw,
                    shot=shot,
                    read=read,
                    sigma=args.hot_pixel_sigma,
                    ratio=args.hot_pixel_ratio,
                    min_delta=args.hot_pixel_min_delta,
                    clusters=args.hot_pixel_clusters,
                    pattern=metadata.pattern,
                )
                hot_pixels = {"enabled": True, **correction}
                print(f"Repaired {correction['corrected_pixels']} hot pixels", flush=True)
            rgb, stats = restore_tiled(
                model,
                raw,
                color_indices(metadata.pattern),
                shot=shot,
                read=read,
                tile=args.tile,
                overlap=args.overlap,
                batch_size=args.batch_size,
                device=args.device,
                wb=metadata.white_balance,
                matrix=metadata.camera_to_srgb,
                precision=args.precision,
                refinement_precision="float32",
                self_ensemble=args.self_ensemble,
                guard_highlights=args.guard_highlights,
                fused_vst=args.fused_vst,
                skip_clipped_context=args.skip_clipped_context,
                partial_clipping=args.partial_clipping,
                neutral_highlights=args.neutral_highlights,
                adc_detail=args.adc_detail and args.shot is not None,
            )
            stats["adc_detail"]["requested"] = args.adc_detail
            del raw
            scale = (
                max(1.0, float(rgb.max()))
                if args.linear_headroom == "auto"
                else args.linear_headroom
            )
            adapted = adapt_darktable_xmp(xmp_data, linear_headroom=scale)
            provenance = {
                "linear_headroom": scale,
                "darktable_nominal_white": round(65535 / scale),
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "source_sha256": source_hash,
                "xmp_sha256": xmp_hash,
                "shot": shot,
                "read": read,
                "noise_method": noise_method,
                "noise_estimate": estimate.to_dict() if estimate else None,
                "inference": stats,
                "hot_pixels": hot_pixels,
            }
            write_dng(
                dng,
                rgb.permute(1, 2, 0).numpy(),
                metadata=metadata,
                provenance=provenance,
                linear_headroom=scale,
                xmp=adapted,
                output_root=output,
                overwrite=args.overwrite,
            )
            del rgb
            gc.collect()
            metadata_copied = copy_capture_metadata(source, dng)
            sidecar = render_darktable_jpeg(
                dng,
                xmp,
                jpeg,
                executable=args.darktable_cli,
                output_root=output,
                quality=args.jpeg_quality,
                overwrite=args.overwrite,
            )
            copy_capture_metadata(source, jpeg)
            if (
                source.stat().st_size != source_stat.st_size
                or source.stat().st_mtime_ns != source_stat.st_mtime_ns
                or digest(xmp) != xmp_hash
            ):
                raise RuntimeError("Source changed during export")
            manifest["completed"].append(
                {
                    "source": str(source),
                    "xmp": str(xmp),
                    **provenance,
                    "capture_exif_copied": metadata_copied,
                    "outputs": [
                        {"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}
                        for path in (dng, jpeg, sidecar)
                    ],
                }
            )
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(manifest_path)
            print(f"Exported {dng.name} and {jpeg.name}", flush=True)
    return manifest


if __name__ == "__main__":
    run(parser().parse_args())
