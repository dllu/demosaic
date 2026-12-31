"""Restore a Bayer photograph to a 16-bit TIFF."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .formats import PATTERNS
from .inputs import read_input
from .release_models import MODES, cache_directory, checkpoint_path, default_mode, mode_digest
from .safety import inference_path


def parser():
    root = argparse.ArgumentParser(prog="demosaic", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("infer", help="Restore a camera RAW or single-channel Bayer array")
    infer.add_argument("input", type=Path)
    infer.add_argument("output", type=Path, help="Linear camera RGB TIFF")
    infer.add_argument(
        "--mode",
        choices=(*MODES, "direct-ca", "spectral-ca", "unified", "quality2"),
        metavar="MODE",
        default=default_mode(),
        help="Quality 2 with locally installed weights, otherwise Fast (default here: %(default)s). "
        "See docs/usage.md for earlier modes.",
    )
    infer.add_argument(
        "--blur-sigma",
        type=float,
        nargs=3,
        metavar=("R", "G", "B"),
        help="Unified optical blur prior in native sensor pixels",
    )
    infer.add_argument("--checkpoint", type=Path, help="Use a standalone Unified or Quality 2 checkpoint")
    infer.add_argument(
        "--ca-prior",
        choices=("auto", "embedded", "blind", "refined", "validated", "decentered"),
        default="auto",
        help="Unified lens field. Quality 2 validates radial fits on held-out sensor quadrants by default. Refined fits all radial offsets. Decentered tests 2D translations per color on held-out patches.",
    )
    infer.add_argument(
        "--spectral-checkpoint",
        type=Path,
        help="Use a compatible trained Spectral CA checkpoint and record its SHA256",
    )
    infer.add_argument("--unified-engine-dir", type=Path, help="Use a local checkpoint-bound unified TensorRT export")
    infer.add_argument("--benchmark-deep-fp8", action="store_true",
                       help="Research timing only. Accept a deep FP8 engine with separate stress tolerances")
    infer.add_argument("--native-optical-graph", action="store_true",
                       help="Experimental full optical replay with a local native TensorRT engine")
    infer.add_argument(
        "--spectral-engine-dir",
        type=Path,
        help="Compile and cache the Spectral CA denoising backbone with TensorRT 11",
    )
    infer.add_argument(
        "--calibrated-optics",
        action="store_true",
        help="Use spatially validated color offsets, a diffraction prior and calibrated highlight support with the optical checkpoint",
    )
    infer.add_argument(
        "--anchor-dark-noise",
        action="store_true",
        help="Scale the nominal ISO noise prior to a well-supported dark-patch variance",
    )
    infer.add_argument(
        "--clipped-lights",
        action="store_true",
        help="Lift weak channels in small, jointly saturated lamp cores (quality2 or unified)",
    )
    infer.add_argument("--preview", type=Path, help="Also write a viewable sRGB16 TIFF")
    infer.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Export a region in visible sensor coordinates",
    )
    infer.add_argument(
        "--joint-ca",
        action="store_true",
        help="Fit edges to calibrated Bayer positions (Quality, nine-knot Fuji RAF)",
    )
    infer.add_argument("--ca-weights", type=Path, help="Learned CFA component for --joint-ca")
    noise = infer.add_argument_group("noise (estimated from the photo by default)")
    noise.add_argument("--noise-profile", type=Path, help="JSON from demosaic noise-profile")
    noise.add_argument(
        "--shot", type=float, help="Shot coefficient in variance = shot × signal + read"
    )
    noise.add_argument(
        "--read", type=float, help="Normalized read-noise variance, used with --shot"
    )
    arrays = infer.add_argument_group("single-channel NPY or TIFF input")
    arrays.add_argument("--pattern", choices=PATTERNS, default="RGGB")
    arrays.add_argument("--black", type=float, default=0)
    arrays.add_argument("--white", type=float, default=65535)
    profile = commands.add_parser(
        "noise-profile", help="Measure shot/read noise for a camera and ISO"
    )
    profile.add_argument("input", type=Path)
    profile.add_argument("output", type=Path, help="Profile JSON")
    return root


def read_observation(args):
    from .calibration import estimate_noise

    profile = None
    if args.noise_profile:
        if args.shot is not None or args.read is not None:
            raise ValueError("Choose a noise profile or explicit --shot and --read")
        profile = json.loads(args.noise_profile.read_text())
        if not isinstance(profile, dict):
            raise ValueError("Expected a noise profile JSON object")
        estimate = profile.get("estimate", profile)
        if not isinstance(estimate, dict) or not estimate.get("reliable"):
            raise ValueError("The noise profile has no reliable fit")
        shot, read, method = estimate.get("shot"), estimate.get("read"), "profile"
    else:
        shot, read, method = args.shot, args.read, "explicit"
    raw, meta, pattern, wb, matrix, flip, _ = read_input(args, profile)
    if profile is None and shot is None and read is None:
        estimate = estimate_noise(raw, metadata=meta)
        if estimate.reliable:
            shot, read, method = estimate.shot, estimate.read, "flat-patch fit"
        elif meta and meta.iso:
            from .noise import Sensor

            shot, read = Sensor(iso=meta.iso).coefficients()
            method = f"nominal ISO {meta.iso} ({estimate.reason})"
            if getattr(args, "anchor_dark_noise", False):
                from .optical_calibration import anchored_noise

                anchored = anchored_noise(estimate, shot, read)
                if anchored != (shot, read):
                    shot, read = anchored
                    method = f"one-point dark variance, nominal ISO {meta.iso} shot/read ratio"
        else:
            raise ValueError(
                "Cannot estimate noise or read the ISO. Supply --shot and --read "
                "or a matched --noise-profile."
            )
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (shot, read)):
        raise ValueError("Supply both --shot and --read as finite, nonnegative numbers")
    return raw, meta, pattern, wb, matrix, flip, shot, read, method


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        payload = Path(staging) / "output.json"
        payload.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
        payload.replace(path)


def destinations(args, checkpoint):
    outputs = [inference_path(args.output), inference_path(args.output.with_suffix(".json"))]
    if args.preview:
        outputs.append(inference_path(args.preview))
    for path in [args.output, args.preview]:
        if path and path.suffix.lower() not in (".tiff", ".tif"):
            raise ValueError("Choose .tif or .tiff for image outputs")
    inputs = {args.input.resolve(), checkpoint.resolve()}
    if getattr(args, "ca_weights", None):
        inputs.add(args.ca_weights.resolve())
    if args.noise_profile:
        inputs.add(args.noise_profile.resolve())
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        raise ValueError(
            "Input, checkpoint, profile, TIFFs and JSON sidecar must have distinct paths"
        )
    return outputs


def load_mode(name, checkpoint, expected_sha256):
    """Load and verify an endpoint with the same runtime used by the public command."""
    from importlib.util import find_spec

    if name in ("unified", "quality2"):
        from .unified_inference import load_unified

        return load_unified(checkpoint, expected_sha256, quality2=name == "quality2")

    if name == "spectral-ca":
        from safetensors import safe_open

        from .spectral_ca import build_spectral

        if find_spec("scipy") is None:
            raise ValueError("Install the ca extra with uv sync --locked --extra ca")
        with checkpoint.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("Spectral CA checkpoint hash mismatch")
        with safe_open(checkpoint, framework="pt") as f:
            md = f.metadata()
        if md["parent"] != MODES["quality"].sha256:
            raise ValueError("Unexpected Spectral CA backbone")
        model, options = build_spectral(checkpoint)
        if model.measurements.harmonics and options["device"] == "cuda":
            options.update(tile=768, overlap=32, batch_size=2)
        return model, {"loaded_sha256": digest, "step": int(md["step"])}, options

    if name == "direct-ca":
        import torch
        from safetensors import safe_open

        from .ca_direct import load_direct

        if find_spec("scipy") is None:
            raise ValueError("Install the ca extra with uv sync --locked --extra ca")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(4)
        model, digest = load_direct(checkpoint, device)
        if digest != expected_sha256:
            raise ValueError("Direct CA checkpoint hash mismatch")
        with safe_open(checkpoint, framework="pt") as f:
            step = int(f.metadata()["step"])
        return model, {"loaded_sha256": digest, "step": step}, {"tile": 512, "device": device}

    mode = MODES[name]
    fast = name == "fast"
    if fast and find_spec("tensorrt") is None:
        raise ValueError(
            "Fast mode requires TensorRT 11. Install tensorrt-cu13==11.4.0.106 "
            "or use --mode quality."
        )
    import torch

    from .inference import load_checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if fast and device != "cuda":
        raise ValueError("Fast mode needs a CUDA GPU. Use --mode quality on CPU.")
    precision = "float16" if device == "cuda" else "float32"
    model, state = load_checkpoint(
        checkpoint,
        device,
        tiled_inference=True,
        defer_frozen_dino=fast,
        expected_sha256=expected_sha256,
    )
    if fast:
        from .trt_inference import prepare_tensorrt

        plans = os.environ.get("DEMOSAIC_ENGINE_DIR") or cache_directory() / "engines"
        prepare_tensorrt(
            model,
            state,
            plans,
            tile=mode.tile,
            batch_size=mode.batch_size,
            precision=precision,
            fp16_encoder=True,
            adaptive_preview=True,
            mixed_output=True,
        )
    options = {
        "tile": mode.tile,
        "overlap": mode.overlap,
        "batch_size": mode.batch_size,
        "device": device,
        "precision": precision,
        "refinement_precision": "float32",
        "fused_vst": device == "cuda",
        "smooth_regions": True,
        "clipped_lights": True,
        "feather_overlap": fast,
        "residual_grain": fast,
        "trt_preview_limit": 16 if fast else None,
    }
    return model, state, options


def prepare_spectral_engine(model, state, options, directory):
    from .trt_inference import prepare_tensorrt

    prepare_tensorrt(
        model.backbone,
        state,
        directory,
        tile=options["tile"],
        batch_size=options["batch_size"],
        precision=options["precision"],
    )


def spectral_engine_receipt(model):
    return {
        **model.backbone.trt_receipt,
        "trunk_tiles": model.backbone.pretrained_rgb.network.trt_engine.tiles,
        "encoder_tiles": model.backbone.context.trt_engine.tiles,
    }


def restore(args):
    start = time.perf_counter()
    if args.ca_weights and not args.joint_ca:
        raise ValueError("--ca-weights requires --joint-ca")
    if args.joint_ca and args.mode != "quality":
        raise ValueError("--joint-ca requires --mode quality")

    direct = args.mode == "direct-ca"
    spectral = args.mode == "spectral-ca"
    unified = args.mode in ("unified", "quality2")
    if getattr(args, "clipped_lights", False) and not unified:
        raise ValueError("--clipped-lights requires --mode quality2 or unified")
    expected = mode_digest(args.mode)
    standalone_path = getattr(args, "checkpoint", None)
    prior_policy = getattr(args, "ca_prior", "auto")
    if not unified and (standalone_path or prior_policy != "auto"):
        raise ValueError("--checkpoint and --ca-prior require --mode unified or quality2")
    override = getattr(args, "spectral_checkpoint", None)
    engine_dir = getattr(args, "spectral_engine_dir", None)
    naf_dir = getattr(args, "unified_engine_dir", None)
    fp8_benchmark = getattr(args, "benchmark_deep_fp8", False)
    if fp8_benchmark and (not naf_dir or args.mode != "unified" or not standalone_path):
        raise ValueError("FP8 benchmark requires an explicit unified checkpoint and engine")
    if naf_dir and not unified:
        raise ValueError("--unified-engine-dir requires --mode unified or quality2")
    if getattr(args, "native_optical_graph", False) and not naf_dir:
        raise ValueError("--native-optical-graph requires --unified-engine-dir")
    if getattr(args, "calibrated_optics", False) and not spectral:
        raise ValueError("--calibrated-optics requires --mode spectral-ca")
    if (override or engine_dir) and not spectral:
        raise ValueError("Spectral checkpoint and engine options require --mode spectral-ca")
    override = standalone_path or override
    checkpoint = override or checkpoint_path(args.mode)
    if override and args.mode != "quality2":
        with checkpoint.open("rb") as stream:
            expected = hashlib.file_digest(stream, "sha256").hexdigest()
    linear, sidecar, *preview = destinations(args, checkpoint)
    with ThreadPoolExecutor(max_workers=1) as pool:
        observation = pool.submit(read_observation, args)
        model, state, options = load_mode(args.mode, checkpoint, expected)
        if naf_dir:
            from .naf_engine import load_naf_engine

            naf_digest = load_naf_engine(naf_dir, model, state, options, fp8_benchmark=fp8_benchmark)
            if getattr(args, "native_optical_graph", False):
                options["native_optical_graph"] = True
        if engine_dir:
            prepare_spectral_engine(model, state, options, engine_dir)
        raw, meta, pattern, wb, matrix, flip, shot, read, method = observation.result()
    from .cfa import color_indices
    from .inference import restore_tiled
    from .io import write_preview16, write_rgb16

    restore_image = restore_tiled
    if getattr(args, "blur_sigma", None) is not None and not unified:
        raise ValueError("--blur-sigma requires --mode unified or quality2")
    if unified:
        from .unified_inference import camera_blur, observation_prior

        field, metadata = observation_prior(
            args.input, raw, pattern, shot, read, prior_policy, camera=meta is not None,
            device=options["device"], quality2=args.mode == "quality2",
        )
        explicit = getattr(args, "blur_sigma", None)
        if explicit is not None:
            if any(not math.isfinite(v) or v < 0 for v in explicit):
                raise ValueError("Blur sigma must be finite and nonnegative")
            model.optical_sigma = explicit
            metadata["blur"] = {"source": "explicit", "sigma_rgb_px": explicit}
        else:
            model.optical_sigma, metadata["blur"] = camera_blur(args.input, camera=meta is not None)
        if getattr(model, "calibrated_detector", False) or getattr(model, "sensor_frame_geometry", False):
            from .unified_inference import detector_cutoffs
            cutoffs = detector_cutoffs(meta, black=args.black, white=args.white)
            model.saturation_cutoff = cutoffs
            metadata["saturation_cutoffs_per_phase"] = cutoffs
        options["lens_profile"] = field
        if getattr(args, "clipped_lights", False):
            options["clipped_lights"] = True
    if direct or spectral:
        from .ca_direct import capture_field, restore_direct

        field, calibration = capture_field(
            args.input, raw, pattern, shot, read, camera=meta is not None
        )
        if getattr(args, "calibrated_optics", False):
            from .optical_calibration import capture_calibration

            if getattr(model, "optical_readout", None) is None or meta is None:
                raise ValueError(
                    "--calibrated-optics requires a camera RAW and the optical Spectral CA checkpoint"
                )
            field, extra = capture_calibration(args.input, raw, pattern, shot, read, field)
            model.optical_sigma = extra["diffraction_sigma_rgb_pixels"]
            model.calibrated_optics = True
            calibration["optical_calibration"] = extra
        if direct:
            restore_image = restore_direct
            options["profile"] = field
        else:
            options["lens_profile"] = field
    if args.joint_ca:
        from importlib.util import find_spec

        if find_spec("scipy") is None:
            raise ValueError("Install the ca extra with uv sync --locked --extra ca")
        from .ca_edges import restore_joint_ca
        from .lateral_ca import RadialCA

        restore_image = restore_joint_ca
        options["profile"] = RadialCA.from_raf(args.input)
        from .ca_component import load_component

        options["component"], component_sha = load_component(args.ca_weights, options["device"])
    rgb, stats = restore_image(
        model,
        raw,
        color_indices(pattern),
        shot=shot,
        read=read,
        wb=wb,
        matrix=matrix,
        roi=args.roi,
        **options,
    )
    if unified:
        stats["joint_ca"] = {"method": "unified-gat", **metadata}
        if "read_likelihood" in state:
            stats["read_likelihood"] = state["read_likelihood"]
    if naf_dir:
        stats["unified_neural_engine"] = {"sha256": naf_digest, "tiles": model.neural_engine.tiles}
        if getattr(model.neural_engine, "plans", None):
            stats["unified_neural_engine"]["unit"] = "hidden patches within sensor tiles"
    if engine_dir:
        stats["spectral_backbone_engine"] = spectral_engine_receipt(model)
    if spectral:
        stats["joint_ca"] = {
            "profile": vars(field),
            "method": "spectral-ca",
            "backbone_sha256": MODES["quality"].sha256,
        }
    if direct or spectral:
        stats["joint_ca"].update(calibration)
    if args.joint_ca:
        stats["joint_ca"]["component_sha256"] = component_sha
    headroom = max(1.0, float(rgb.max()))
    write_rgb16(
        linear, rgb.permute(1, 2, 0).numpy(), metadata=meta, flip=flip, linear_headroom=headroom
    )
    if preview:
        write_preview16(preview[0], rgb, wb, matrix, metadata=meta, flip=flip)
    write_json(
        sidecar,
        {
            **stats,
            "mode": args.mode,
            "input": str(args.input),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": state["loaded_sha256"],
            "step": state["step"],
            "linear_headroom": headroom,
            "raw_metadata": asdict(meta) if meta else None,
            "pattern": pattern,
            "shot": shot,
            "read": read,
            "noise_method": method,
            "noise_profile": str(args.noise_profile) if args.noise_profile else None,
            "end_to_end_seconds": time.perf_counter() - start,
        },
    )
    print(f"Wrote {linear} ({args.mode}, {method}, {time.perf_counter() - start:.2f} s)")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "infer":
            if not args.input.is_file():
                raise FileNotFoundError(args.input)
            restore(args)
        else:
            from .calibration import estimate_noise
            from .io import read_raw

            out = inference_path(args.output)
            if out == args.input.resolve() or out.suffix.lower() != ".json":
                raise ValueError("Choose a separate .json output for the noise profile")
            raw, meta = read_raw(args.input)
            fit = estimate_noise(raw, metadata=meta)
            write_json(out, {"raw_metadata": asdict(meta), "estimate": fit.to_dict()})
            print(f"{out}: {fit.reason}")
    except (ValueError, OSError) as error:
        sys.exit(f"demosaic: {error}")
