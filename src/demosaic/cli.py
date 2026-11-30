"""Command-line data preparation, training, evaluation and RAW inference."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .formats import COMPUTE_DTYPES, REFINEMENT_DTYPES
from .safety import writable_path


def linear_headroom_arg(value):
    if value == "auto":
        return value
    scale = float(value)
    if not np.isfinite(scale) or scale < 1:
        raise argparse.ArgumentTypeError("choose auto or a finite scale of at least one")
    return scale


def _read_inference_input(args, profile):
    from .io import read_raw

    started = time.perf_counter()
    suffix = args.input.suffix.lower()
    metadata = None
    if suffix in (".npy", ".tif", ".tiff"):
        if suffix == ".npy":
            raw = np.load(args.input, allow_pickle=False)
        else:
            import tifffile

            raw = tifffile.imread(args.input)
        if args.white <= args.black:
            raise ValueError("White level must exceed black level")
        if raw.ndim != 2:
            raise ValueError("Expected single-channel Bayer data")
        raw = (raw.astype(np.float32) - args.black) / (args.white - args.black)
        pattern, wb, matrix, flip = args.pattern, None, None, 0
    else:
        raw, metadata = read_raw(args.input)
        pattern, wb, matrix, flip = (
            metadata.pattern,
            metadata.white_balance,
            metadata.camera_to_srgb,
            metadata.flip,
        )
        if profile and profile.get("raw_metadata"):
            identity = profile["raw_metadata"]
            if identity["camera"] != metadata.camera or identity.get("iso") != metadata.iso:
                raise ValueError("Noise profile camera/ISO differs from this RAW")
    return raw, metadata, pattern, wb, matrix, flip, time.perf_counter() - started


def configure_tensorrt(args, model, checkpoint):
    if (
        getattr(args, "trt_fused_pyramid", False) or getattr(args, "trt_pyramid_level", 3) != 3
    ) and args.tensorrt_cache is None:
        raise ValueError("TensorRT pyramid options require --tensorrt-cache")
    if getattr(args, "trt_mixed_output", False) and args.tensorrt_cache is None:
        raise ValueError("--trt-mixed-output requires --tensorrt-cache")
    if args.trt_fp16_encoder and args.tensorrt_cache is None:
        raise ValueError("--trt-fp16-encoder requires --tensorrt-cache")
    if args.trt_adaptive_preview and args.tensorrt_cache is None:
        raise ValueError("--trt-adaptive-preview requires --tensorrt-cache")
    if getattr(args, "trt_preview_limit", None) is not None and (
        args.trt_preview_limit < 0
        or not args.trt_adaptive_preview
        or getattr(args, "fast_scene_detail", False)
    ):
        raise ValueError(
            "--trt-preview-limit requires a nonnegative count and native tiled adaptive TensorRT inference"
        )
    if args.tensorrt_cache is not None:
        from .trt_inference import prepare_tensorrt

        prepare_tensorrt(
            model,
            checkpoint,
            args.tensorrt_cache,
            tile=args.tile,
            batch_size=args.batch_size,
            precision=args.precision,
            fp16_encoder=args.trt_fp16_encoder,
            adaptive_preview=args.trt_adaptive_preview,
            fused_pyramid=getattr(args, "trt_fused_pyramid", False),
            pyramid_level=getattr(args, "trt_pyramid_level", 3),
            **({"mixed_output": True} if getattr(args, "trt_mixed_output", False) else {}),
        )


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Bin licensed Commons images to linear 16-bit caches"
    )
    prepare.add_argument("--source", type=Path, default=Path("/mnt/external/qi"))
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--limit", type=int, default=0)
    prepare.add_argument("--factor", type=int, default=8)
    prepare.add_argument("--min-size", type=int, default=256)
    prepare.add_argument("--workers", type=int, default=2)
    prepare.add_argument(
        "--selection-manifest",
        type=Path,
        help="Reprepare a frozen source selection at a new bin factor, preserving its splits",
    )
    training = commands.add_parser("train")
    training.add_argument("config", type=Path)
    training.add_argument("--resume", type=Path)
    training.add_argument(
        "--initialize", type=Path, help="Warm-start model weights with a fresh optimizer"
    )
    training.add_argument(
        "--stop-after", type=int, help="Save and exit after this many additional steps"
    )
    evaluate = commands.add_parser(
        "evaluate", help="Fixed held-out camera-linear and rendered PSNR"
    )
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--patch-size", type=int, default=256)
    evaluate.add_argument("--batch-size", type=int, default=4)
    evaluate.add_argument("--max-batches", type=int, default=0)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument(
        "--rawnind", type=Path, help="Directory containing separately fetched reference"
    )
    infer = commands.add_parser("infer", help="Camera RAW or 16-bit Bayer NPY/TIFF to RGB16 TIFF")
    infer.add_argument("checkpoint", type=Path)
    infer.add_argument("input", type=Path)
    infer.add_argument("output", type=Path)
    infer.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Export a native visible-sensor region using the full-frame tile grid",
    )
    infer.add_argument("--preview", type=Path, help="Optional color-managed sRGB16 TIFF")
    infer.add_argument(
        "--linear-headroom",
        type=linear_headroom_arg,
        metavar="SCALE|auto",
        help="Camera-linear value encoded as TIFF white (auto fits the frame, 4 reserves two stops)",
    )
    infer.add_argument("--pattern", choices=("RGGB", "BGGR", "GRBG", "GBRG"), default="RGGB")
    infer.add_argument("--black", type=float, default=0)
    infer.add_argument("--white", type=float, default=65535)
    infer.add_argument(
        "--neutral-highlights",
        action="store_true",
        help="Reduce casts in jointly saturated white highlights for exposure edits",
    )
    infer.add_argument(
        "--adc-detail",
        action="store_true",
        help="Transfer uncensored Bayer detail when explicitly using --shot 0 --read 0",
    )
    infer.add_argument(
        "--feather-overlap",
        action="store_true",
        help="Taper the outer 16 pixels at tile overlaps to suppress straight color seams",
    )
    infer.add_argument(
        "--residual-grain",
        action="store_true",
        help="Suppress residual color and luminance grain on native tiles using the sensor noise prior",
    )
    scene_modes = infer.add_mutually_exclusive_group()
    infer.add_argument(
        "--native-speed",
        action="store_true",
        help="Use native Bayer tiles at 1152/64, batch one and mixed-precision TensorRT on GB10",
    )
    scene_modes.add_argument(
        "--native-100mp",
        action="store_true",
        help="Use the measured 1472/16 native GB10 photo profile with mixed output, "
        "flat shading, feathered overlap, residual grain control and automatic TIFF headroom",
    )
    infer.add_argument(
        "--mesh-carriers",
        action="store_true",
        help="Fit recurring wire detail in at most 32 RAW-supported native regions (requires the eval extra)",
    )
    scene_modes.add_argument(
        "--fast-scene-detail",
        action="store_true",
        help="Use spatially adaptive Bayer inference and native detail recovery (GB10 speed profile)",
    )
    scene_modes.add_argument(
        "--scene-detail",
        action="store_true",
        help="Fit smooth fields and repeating detail from the surrounding Bayer RAW (requires SciPy)",
    )
    scene_modes.add_argument(
        "--flat-shading",
        action="store_true",
        help="Correct low-frequency shading in regions consistent with a smooth Bayer field",
    )
    infer.add_argument(
        "--detail-flow",
        type=Path,
        help="Measurement-conditioned flow checkpoint for its trained packed parent",
    )
    infer.add_argument("--flow-strength", type=float, default=1.0)
    infer.add_argument("--flow-steps", type=int, choices=(1, 2, 3, 4), default=2)
    infer.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Replay fixed tile batches through captured CUDA graphs",
    )
    infer.add_argument(
        "--scene-screen-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Batched rejection tests for --scene-detail",
    )
    infer.add_argument("--shot", type=float, help="Var(y|x) = shot*x + read")
    infer.add_argument("--read", type=float, help="Normalized read-noise variance")
    infer.add_argument(
        "--noise-profile", type=Path, help="Reliable estimate from noise-profile command"
    )
    infer.add_argument("--tile", type=int, default=256)
    infer.add_argument("--overlap", type=int)
    infer.add_argument("--batch-size", type=int, default=4)
    infer.add_argument("--device", default="cuda")
    infer.add_argument(
        "--phase-harmonic",
        action="store_true",
        help="Experimental RAW-supported periodic-detail refinement after neural inference",
    )
    infer.add_argument(
        "--phase-harmonic-stride",
        type=int,
        default=128,
        help="Even native stride2..192 for optional fixed256-pixel harmonic patches",
    )
    infer.add_argument(
        "--phase-harmonic-envelope",
        choices=("detail", "cross", "wide", "sparse", "edge", "complex", "scalar"),
        default="detail",
        help="Detail restores amplitude inside cross-phase support; cross/wide/sparse/edge and earlier complex/scalar modes remain available",
    )
    infer.add_argument(
        "--phase-harmonic-device",
        help="TV solver device; defaults to the neural device (cpu selects the reference)",
    )
    infer.add_argument(
        "--phase-harmonic-refine-frequency",
        action="store_true",
        help="Refine active wave frequencies between FFT bins (automatic with sparse/wide/cross/detail)",
    )
    infer.add_argument(
        "--guard-highlights",
        action="store_true",
        help="With CUDA float16, evaluate tiles containing normalized RAW values >=0.98 in IEEE FP32",
    )
    infer.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Autotune CUDA FP32 tiles (adds startup time;16GiB allocator cap)",
    )
    benchmark = commands.add_parser(
        "benchmark", help="Measure actual tiled large-image restoration"
    )
    benchmark.add_argument("checkpoint", type=Path)
    benchmark.add_argument("--height", type=int, default=10000)
    benchmark.add_argument("--width", type=int, default=10000)
    benchmark.add_argument("--tile", type=int, default=512)
    benchmark.add_argument("--overlap", type=int, default=64)
    benchmark.add_argument("--batch-size", type=int, default=8)
    benchmark.add_argument("--device", default="cuda")
    benchmark.add_argument("--output", type=Path, required=True)
    profile = commands.add_parser(
        "noise-profile", help="Estimate shot/read noise from flat RAW patches"
    )
    profile.add_argument("input", type=Path)
    profile.add_argument("output", type=Path)
    profile.add_argument("--patch", type=int, default=32)
    profile.add_argument("--max-patches", type=int, default=4096)
    quality = commands.add_parser("quality", help="Paired CFA/noise/exposure quality suite")
    quality.add_argument("checkpoint", type=Path, nargs="+")
    quality.add_argument("--manifest", type=Path, required=True)
    quality.add_argument("--output", type=Path, required=True)
    quality.add_argument("--config", type=Path, default=Path("configs/evaluation.yaml"))
    quality.add_argument("--split", choices=("val", "test"), default="val")
    quality.add_argument("--patch-size", type=int, default=256)
    quality.add_argument("--batch-size", type=int, default=4)
    quality.add_argument("--limit", type=int, default=0)
    quality.add_argument("--synthetic-count", type=int, default=8)
    quality.add_argument("--rawnind", type=Path)
    quality.add_argument("--gaussian-reference", type=Path)
    quality.add_argument("--nonlocal-reference", type=Path)
    quality.add_argument("--device", default="cuda")
    for command in (infer, benchmark):
        command.add_argument(
            "--tensorrt-cache",
            type=Path,
            help="Compile and cache FP16 DRUNet and DINO engines in this directory",
        )
        command.add_argument(
            "--partial-clipping",
            action="store_true",
            help="Estimate flat, partly clipped sensor channels from nearby Bayer samples",
        )
        command.add_argument(
            "--trt-adaptive-preview",
            action="store_true",
            help="Halve the DINO preview on FP16 batches with under one percent near-white samples per tile",
        )
        command.add_argument(
            "--trt-preview-limit",
            type=int,
            metavar="TILES",
            help="Use half-resolution DINO throughout if adaptive FP16 batches need more native preview tiles than this count",
        )
        command.add_argument(
            "--trt-mixed-output",
            action="store_true",
            help="Use FP16 operands and FP32 accumulation in the native RGB output convolution",
        )
        command.add_argument(
            "--trt-fused-pyramid",
            action="store_true",
            help="Fuse the trained scene pyramid into the DINO engine",
        )
        command.add_argument(
            "--trt-pyramid-level",
            type=int,
            choices=range(1, 6),
            default=3,
            help="TensorRT builder optimization level for DINO",
        )
        command.add_argument(
            "--trt-fp16-encoder",
            action="store_true",
            help="Use FP16 residual sums in the first hidden DRUNet encoder stage",
        )
        command.add_argument(
            "--skip-clipped-context",
            action="store_true",
            help="Bypass DINO on broadly clipped tiles when the first two neutral channels clip within 2/3 stop",
        )
        command.add_argument(
            "--fused-vst",
            action="store_true",
            help="Fuse the CUDA variance-stabilizing table inverse (requires Triton)",
        )
    for command in (infer, benchmark, quality):
        command.add_argument(
            "--self-ensemble",
            choices=("none", "dihedral8"),
            default="none",
            help="Optional eight-view checkpoint quality mode; references keep one view",
        )
    for command in (infer, benchmark, quality):
        command.add_argument(
            "--precision",
            choices=COMPUTE_DTYPES,
            default="bfloat16",
            help="Neural compute precision; physical interpolation/color stays FP32",
        )
    for command in (evaluate, infer, benchmark, quality):
        command.add_argument(
            "--refinement-precision",
            choices=REFINEMENT_DTYPES,
            default="float32",
            help="RGB correction neural precision; sensor maps and scaling stay FP32",
        )
    audit = commands.add_parser(
        "audit-split", help="Screen protected splits for perceptual duplicates"
    )
    audit.add_argument("manifest", type=Path)
    audit.add_argument("output", type=Path)
    infer.set_defaults(tile=None, batch_size=None, precision=None)
    return root


def dump(path, data):
    path = writable_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2), flush=True)


def resolve_inference_profile(args):
    if args.native_100mp:
        args.native_speed = True
        args.flat_shading = args.feather_overlap = args.residual_grain = True
        args.trt_mixed_output = True
        if args.tile is None:
            args.tile = 1472
        if args.trt_preview_limit is None:
            args.trt_preview_limit = 16
    if args.overlap is None:
        args.overlap = 16 if args.native_100mp else 64
    if args.linear_headroom is None:
        args.linear_headroom = "auto" if args.native_100mp else 1.0
    if getattr(args, "mesh_carriers", False) and (args.fast_scene_detail or args.scene_detail):
        raise ValueError(
            "--mesh-carriers already includes native wire fitting; choose one detail mode"
        )
    if getattr(args, "residual_grain", False) and args.fast_scene_detail:
        raise ValueError("--residual-grain operates on native-resolution tiles")
    if args.native_speed and args.fast_scene_detail:
        raise ValueError("Choose native-resolution or spatially binned inference")
    if args.native_speed and args.tensorrt_cache is None:
        args.tensorrt_cache = Path(".cache/tensorrt")
    speed = args.native_speed or args.fast_scene_detail
    if args.tile is None:
        args.tile = 1152 if speed else 256
    if args.batch_size is None:
        args.batch_size = 1 if speed else 4
    if args.precision is None:
        args.precision = "float16" if speed else "bfloat16"
    if speed and args.tensorrt_cache is not None:
        args.trt_fp16_encoder = args.trt_adaptive_preview = args.fused_vst = True


def _configure_torch():
    import torch

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    return torch


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "infer":
        resolve_inference_profile(args)
    else:
        torch = _configure_torch()
    if args.command == "prepare":
        from .prepare import prepare_commons

        prepare_commons(
            args.source,
            args.output,
            limit=args.limit,
            factor=args.factor,
            min_size=args.min_size,
            workers=args.workers,
            selection_manifest=args.selection_manifest,
        )
    elif args.command == "train":
        from .train import train

        train(
            args.config, resume=args.resume, initialize=args.initialize, stop_after=args.stop_after
        )
    elif args.command == "evaluate":
        from torch.utils.data import DataLoader

        from .data import CleanDataset
        from .inference import load_checkpoint
        from .train import evaluate

        model, checkpoint = load_checkpoint(
            args.checkpoint, args.device, refinement_precision=args.refinement_precision
        )
        loader = DataLoader(
            CleanDataset(args.manifest, args.split, args.patch_size), batch_size=args.batch_size
        )
        scores = evaluate(model, loader, args.device, max_batches=args.max_batches)
        if args.rawnind:
            from .reference import load_rawnind

            for gain_mode in ("input-mean", "cfa-ls"):
                baseline = load_rawnind(args.rawnind, gain_mode=gain_mode, device=args.device)
                reference_scores = evaluate(
                    baseline, loader, args.device, max_batches=args.max_batches, amp=False
                )
                scores[f"rawnind_{gain_mode}"] = reference_scores
                del baseline
        dump(
            args.output,
            {
                "checkpoint": str(args.checkpoint),
                "step": checkpoint["step"],
                "manifest": str(args.manifest),
                "split": args.split,
                "patch_size": args.patch_size,
                "sources": len(loader.dataset),
                "batch_size": args.batch_size,
                "evaluated_images": min(len(loader.dataset), args.max_batches * args.batch_size)
                if args.max_batches > 0
                else len(loader.dataset),
                "max_batches": args.max_batches,
                "refinement_compute_precision": args.refinement_precision
                if args.device.startswith("cuda")
                else "float32",
                "noise": {"shot": 0.001, "read": 1e-6, "seed": 20261014},
                **scores,
            },
        )
    elif args.command == "infer":
        if args.cuda_graph and args.fast_scene_detail:
            raise ValueError("CUDA tile graph capture uses native tiled inference")
        if args.scene_screen_device == "cuda" and not args.scene_detail:
            raise ValueError("--scene-screen-device cuda requires --scene-detail")
        if args.phase_harmonic and (
            args.phase_harmonic_stride % 2 or not 2 <= args.phase_harmonic_stride <= 192
        ):
            raise ValueError("Phase-harmonic stride must be even and between2 and192")
        end_to_end_started = time.perf_counter()
        if args.guard_highlights and (
            args.device.partition(":")[0] != "cuda"
            or args.precision != "float16"
            or args.refinement_precision != "float32"
        ):
            raise ValueError(
                "--guard-highlights requires CUDA, --precision float16 and FP32 refinement"
            )
        if args.cudnn_benchmark and (
            args.device.partition(":")[0] != "cuda"
            or args.precision != "float32"
            or args.refinement_precision != "float32"
        ):
            raise ValueError(
                "--cudnn-benchmark requires --device cuda and --precision float32 "
                "(including --refinement-precision float32)"
            )
        # Validate all destinations before performing expensive inference.
        output = writable_path(args.output)
        if output == args.input.resolve() or (
            args.preview and args.preview.resolve() == args.input.resolve()
        ):
            raise ValueError("Inference output must not overwrite its input")
        if args.preview:
            writable_path(args.preview)
            if args.preview.resolve() == output:
                raise ValueError("Linear and sRGB output paths must differ")
        if output == args.checkpoint.resolve() or (
            args.preview and args.preview.resolve() == args.checkpoint.resolve()
        ):
            raise ValueError("Inference output must not overwrite its checkpoint")
        profile = None
        if args.noise_profile:
            if args.shot is not None or args.read is not None:
                raise ValueError("Use a noise profile or explicit shot/read coefficients")
            profile = json.loads(args.noise_profile.read_text())
            estimate = profile.get("estimate", profile)
            if not estimate.get("reliable"):
                raise ValueError(f"Noise estimate is not identifiable: {estimate.get('reason')}")
            args.shot, args.read = estimate["shot"], estimate["read"]
        elif args.shot is None or args.read is None:
            raise ValueError("Supply both --shot and --read, or --noise-profile")
        with ExitStack() as stack:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            input_future = pool.submit(_read_inference_input, args, profile)
            # LibRaw decode, black subtraction and EXIF can run during the Torch import.
            torch = _configure_torch()
            from .cfa import color_indices
            from .inference import load_checkpoint, restore_tiled, validate_sensor_roi
            from .io import write_preview16, write_rgb16
            from .precision import cudnn_autotune

            backend_policy = stack.enter_context(
                cudnn_autotune(args.device, enabled=args.cudnn_benchmark, precision=args.precision)
            )
            model_setup_started = time.perf_counter()
            model, checkpoint = load_checkpoint(
                args.checkpoint,
                args.device,
                refinement_precision=args.refinement_precision,
                tiled_inference=True,
                defer_frozen_dino=args.tensorrt_cache is not None,
            )
            checkpoint_setup_seconds = time.perf_counter() - model_setup_started
            raw, metadata, pattern, wb, matrix, flip, input_seconds = input_future.result()
            roi = validate_sensor_roi(args.roi, raw.shape) if args.roi is not None else None
            parent_roi = None if args.phase_harmonic else roi
            if args.scene_detail and roi is not None and not args.phase_harmonic:
                from .scene_plane import detail_context

                parent_roi = detail_context(roi, raw.shape)
            if args.detail_flow is not None:
                from .unfolded_flow import attach_flow

                attach_flow(
                    model,
                    checkpoint["loaded_sha256"],
                    args.detail_flow,
                    alpha=args.flow_strength,
                    steps=args.flow_steps,
                )
            elif args.flow_strength != 1.0 or args.flow_steps != 2:
                raise ValueError("Flow controls require --detail-flow")
            configure_tensorrt(args, model, checkpoint)
            if args.cudnn_benchmark and model.config.rgb_hidden_autocast:
                raise ValueError(
                    "Checkpoint forces hidden half precision; choose an FP32 checkpoint "
                    "for --cudnn-benchmark"
                )
            restore = restore_tiled
            if args.fast_scene_detail:
                from .fast_scene import restore_fast_scene

                restore = restore_fast_scene
            elif args.mesh_carriers:
                from .bounded_mesh import restore_with_mesh

                restore = restore_with_mesh
            rgb, stats = restore(
                model,
                raw,
                color_indices(pattern),
                shot=args.shot,
                read=args.read,
                tile=args.tile,
                overlap=args.overlap,
                batch_size=args.batch_size,
                device=args.device,
                wb=wb,
                matrix=matrix,
                precision=args.precision,
                refinement_precision=args.refinement_precision,
                self_ensemble=args.self_ensemble,
                guard_highlights=args.guard_highlights,
                fused_vst=args.fused_vst,
                **({"cuda_graph": True} if args.cuda_graph else {}),
                skip_clipped_context=args.skip_clipped_context,
                partial_clipping=args.partial_clipping,
                neutral_highlights=args.neutral_highlights,
                flat_shading=args.flat_shading,
                **({"feather_overlap": True} if args.feather_overlap else {}),
                **({"residual_grain": True} if args.residual_grain else {}),
                **(
                    {"trt_preview_limit": args.trt_preview_limit}
                    if args.trt_preview_limit is not None
                    else {}
                ),
                adc_detail=args.adc_detail and profile is None,
                roi=parent_roi,
            )
        if args.detail_flow is not None:
            from .experiments.artifacts import reference

            stats["detail_flow"] = {
                "checkpoint": reference(args.detail_flow),
                "strength": args.flow_strength,
                "steps": args.flow_steps,
            }
        stats["adc_detail"]["requested"] = args.adc_detail
        stats["cudnn_autotune"] = backend_policy
        stats["phase_harmonic"] = {"enabled": False}
        if args.phase_harmonic:
            from .phase_harmonic import refine_phase_harmonics

            corrected, stats["phase_harmonic"] = refine_phase_harmonics(
                raw,
                color_indices(pattern),
                rgb.numpy(),
                shot=args.shot,
                read=args.read,
                stride=args.phase_harmonic_stride,
                envelope=args.phase_harmonic_envelope,
                tv_device=args.phase_harmonic_device or args.device,
                refine_frequency=args.phase_harmonic_refine_frequency,
            )
            rgb = torch.from_numpy(corrected)
            if roi is not None:
                # The harmonic refinement uses a separate global patch grid.
                if not args.scene_detail:
                    x, y, width, height = roi
                    rgb = rgb[:, y : y + height, x : x + width]
                stats["sensor_roi"] = {
                    "xywh": list(roi),
                    "full_grid_tiles": stats["tiles"],
                    "full_frame_phase_harmonic": True,
                }
        if args.scene_detail:
            from .scene_plane import restore_scene_detail

            detail_started = time.perf_counter()
            h, w = raw.shape
            full = (0, 0, w, h)
            packed = np.stack(
                [raw[dy : h - h % 2 : 2, dx : w - w % 2 : 2] for dy in range(2) for dx in range(2)]
            )
            corrected, detail_stats = restore_scene_detail(
                rgb.numpy(),
                packed,
                color_indices(pattern).tolist(),
                parent_roi or full,
                roi or full,
                shot=args.shot,
                read=args.read,
                wb=wb if wb is not None else np.ones(3),
                matrix=matrix if matrix is not None else np.eye(3),
                screen_device=args.scene_screen_device
                if args.scene_screen_device == "cuda"
                else None,
            )
            rgb = torch.from_numpy(corrected)
            stats["scene_detail"] = {
                **detail_stats,
                "screen_device": args.scene_screen_device,
                "seconds": time.perf_counter() - detail_started,
            }
            if roi is not None:
                stats.setdefault("sensor_roi", {})["xywh"] = list(roi)
                stats["sensor_roi"]["scene_detail_parent_xywh"] = list(parent_roi or full)
        linear_headroom = (
            max(1.0, float(rgb.max())) if args.linear_headroom == "auto" else args.linear_headroom
        )
        write_started = time.perf_counter()
        write_rgb16(
            output,
            rgb.permute(1, 2, 0).numpy(),
            metadata=metadata,
            flip=flip,
            linear_headroom=linear_headroom,
        )
        stats["input_read_seconds"] = input_seconds
        stats["linear_write_seconds"] = time.perf_counter() - write_started
        if args.preview:
            preview_started = time.perf_counter()
            write_preview16(args.preview, rgb, wb, matrix, metadata=metadata, flip=flip)
            stats["preview_write_seconds"] = time.perf_counter() - preview_started
        dump(
            output.with_suffix(".json"),
            {
                "input": str(args.input),
                "linear_headroom": linear_headroom,
                "requested_linear_headroom": args.linear_headroom,
                "checkpoint": str(args.checkpoint),
                "step": checkpoint.get("step"),
                "checkpoint_sha256": checkpoint["loaded_sha256"],
                "model_config": model.config.to_dict(),
                "shot": args.shot,
                "read": args.read,
                "pattern": pattern,
                "raw_metadata": asdict(metadata) if metadata else None,
                "noise_profile": str(args.noise_profile) if args.noise_profile else None,
                "checkpoint_setup_seconds": checkpoint_setup_seconds,
                "end_to_end_seconds": time.perf_counter() - end_to_end_started,
                **stats,
            },
        )
    elif args.command == "audit-split":
        from .audit import audit_split

        audit_split(args.manifest, args.output)
    elif args.command == "quality":
        from .suite import run_suite

        run_suite(
            args.checkpoint,
            args.manifest,
            args.output,
            args.config,
            split=args.split,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            limit=args.limit,
            synthetic_count=args.synthetic_count,
            rawnind=args.rawnind,
            device=args.device,
            precision=args.precision,
            refinement_precision=args.refinement_precision,
            gaussian_reference=args.gaussian_reference,
            nonlocal_reference=args.nonlocal_reference,
            self_ensemble=args.self_ensemble,
        )
    elif args.command == "noise-profile":
        from .calibration import estimate_noise
        from .io import read_raw

        writable_path(args.output)
        if args.output.resolve() == args.input.resolve():
            raise ValueError("Noise profile must not overwrite its RAW input")
        raw, metadata = read_raw(args.input)
        estimate = estimate_noise(
            raw, patch=args.patch, max_patches=args.max_patches, metadata=metadata
        )
        dump(
            args.output,
            {
                "method": "flat-patch-Haar-NNLS-ADC-floor-v2",
                "raw_metadata": asdict(metadata),
                "estimate": estimate.to_dict(),
            },
        )
    elif args.command == "benchmark":
        from .cfa import color_indices
        from .inference import load_checkpoint, restore_tiled
        from .suite import freeze_checkpoint

        writable_path(args.output)
        if args.output.resolve() == args.checkpoint.resolve():
            raise ValueError("Benchmark output must not overwrite its checkpoint")
        frozen, digest = freeze_checkpoint(args.checkpoint, args.output.parent / "weights")
        model, checkpoint = load_checkpoint(
            frozen,
            args.device,
            refinement_precision=args.refinement_precision,
            tiled_inference=True,
        )
        configure_tensorrt(args, model, checkpoint)
        # Warm kernels before timing; benchmark records hardware and dimensions.
        raw = torch.rand(args.height, args.width, generator=torch.Generator().manual_seed(42))
        kwargs = {
            "shot": 0.001,
            "read": 1e-6,
            "tile": args.tile,
            "overlap": args.overlap,
            "batch_size": args.batch_size,
            "device": args.device,
            "precision": args.precision,
            "self_ensemble": args.self_ensemble,
            "partial_clipping": args.partial_clipping,
            "fused_vst": args.fused_vst,
            "skip_clipped_context": args.skip_clipped_context,
            **(
                {"trt_preview_limit": args.trt_preview_limit}
                if args.trt_preview_limit is not None
                else {}
            ),
        }
        restore_tiled(model, raw[: args.tile, : args.tile], color_indices("RGGB"), **kwargs)
        rgb, stats = restore_tiled(model, raw, color_indices("RGGB"), **kwargs)
        dump(
            args.output,
            {
                "checkpoint": str(args.checkpoint),
                "checkpoint_snapshot": str(frozen),
                "checkpoint_sha256": digest,
                "model_config": model.config.to_dict(),
                "step": checkpoint.get("step"),
                "hardware": torch.cuda.get_device_name()
                if args.device.startswith("cuda")
                else "cpu",
                "torch": str(torch.__version__),
                "height": args.height,
                "width": args.width,
                "finite": bool(torch.isfinite(rgb).all()),
                "target_seconds": 10,
                "warmed": True,
                **stats,
            },
        )


if __name__ == "__main__":
    main()
