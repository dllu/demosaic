"""Load the independent signed-GAT network and its optional metadata-only lens field."""

import hashlib
import json
import math
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .unified_gat import UnifiedGAT

# Fit on training data only. Bound to the Stage 2 EMA by load_unified.
QUALITY2_READ_TAIL = {"prior": 0.0007527395682213758, "scale": 2.9981097475977143}

UNIFIED_ARCHITECTURES = (
    "NativeSensorBackbone",
    "UnifiedPhysicsGAT",
    "FrameUnifiedGAT",
    "NativeFrameGAT",
    "CameraStemGAT",
    "SensorNAF",
    "PackedSensorNAF",
)


def _fitted_stage_weights(metadata):
    if metadata.get("weights") != "EMA with fitted stage mixture":
        return False
    try:
        donors = json.loads(metadata["stage_fit_sources"])
        coefficients = json.loads(metadata["stage_fit_coefficients"])
        return (
            metadata["architecture"] == "CameraStemGAT"
            and isinstance(donors, dict)
            and len(donors) >= 2
            and metadata["stage_fit_parent"] in donors.values()
            and all(
                isinstance(digest, str)
                and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest)
                for digest in donors.values()
            )
            and len(coefficients) == 9
            and all(
                len(row) == len(donors)
                and all(0 <= x <= 1 for x in row)
                and math.isclose(sum(row), 1.0, abs_tol=1e-6)
                for row in coefficients
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def load_unified(path, expected_sha256, device=None, *, quality2=False):
    from .release_models import QUALITY2_SHA256

    if quality2 and expected_sha256 != QUALITY2_SHA256:
        raise ValueError("Quality 2 requires the Stage 2 optical EMA (24,000 updates)")
    path = Path(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected_sha256:
        if quality2:
            raise ValueError("Quality 2 checkpoint hash mismatch. Supply the Stage 2 optical EMA (24,000 updates)")
        raise ValueError("Unified GAT checkpoint hash mismatch")
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    fitted_head = (
        metadata.get("architecture") in ("PackedSensorNAF", "CameraStemGAT")
        and metadata.get("weights") == "EMA with fitted RGB head"
        and len(metadata.get("output_fit_parent", "")) == 64
    )
    donor_initialization = (
        metadata.get("architecture") in ("CameraStemGAT", "NativeFrameGAT")
        and metadata.get("weights") == "EMA donor initialization"
        and metadata.get("step") == "0"
    )
    if metadata.get("architecture") not in UNIFIED_ARCHITECTURES or not (
        metadata.get("weights") == "EMA"
        or fitted_head
        or donor_initialization
        or _fitted_stage_weights(metadata)
    ):
        raise ValueError("Expected a standalone UnifiedGAT EMA checkpoint")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if metadata["architecture"] == "NativeSensorBackbone":
        from .unified_backbone import DONORS, NativeSensorBackbone

        family = metadata.get("backbone")
        if family not in DONORS or metadata.get("donor") != DONORS[family]:
            raise ValueError("Unexpected native sensor backbone donor binding")
        if not {"sensor_radiometry", "electron_anchors"} <= metadata.keys():
            raise ValueError("Missing native backbone exposure calibration")
        if quality2:
            from .native_detail import DetailNAFNet
            from .read_likelihood import ReadLikelihood

            model = DetailNAFNet(ReadLikelihood(**QUALITY2_READ_TAIL))
        elif "native_detail_likelihood" in metadata:
            from .directional_nafnet import DirectionalNAFNet
            from .native_detail import DetailNAFNet
            from .read_likelihood import ReadLikelihood

            cls = {"local-derivatives-v1": DetailNAFNet,
                   "directional-v2": DirectionalNAFNet,
                   "directional-bounded-v3": DirectionalNAFNet}.get(metadata.get("native_optical_readout"))
            if family != "nafnet" or cls is None:
                raise ValueError("Expected the calibrated optical NAFNet")
            model = cls(ReadLikelihood(**json.loads(metadata["native_detail_likelihood"])))
            if metadata["native_optical_readout"] == "directional-bounded-v3":
                model.joint_bound = True
        elif "native_optical_readout" in metadata:
            from .native_optical import OpticalNAFNet

            if metadata["native_optical_readout"] != "local-derivatives-v1":
                raise ValueError("Unknown native optical readout")
            model = OpticalNAFNet(family)
        else:
            model = NativeSensorBackbone(family)
        if "native_naf_tail" in metadata or "native_shallow_blocks" in metadata:
            from .backbones.native_warm import configure

            configure(model, naf_tail=metadata.get("native_naf_tail", "tanh"),
                      shallow_blocks=int(metadata.get("native_shallow_blocks", "1")))
    elif (
        metadata.get("donor") != "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09"
    ):
        raise ValueError("Unexpected unified teacher binding")
    elif metadata["architecture"] == "CameraStemGAT":
        from .unified_camera_stem import CameraStemGAT

        model = CameraStemGAT()
    elif metadata["architecture"] == "NativeFrameGAT":
        from .unified_native_frame import NativeFrameGAT

        model = NativeFrameGAT()
    elif metadata["architecture"] == "PackedSensorNAF":
        from .unified_packed_naf import PackedSensorNAF

        model = PackedSensorNAF()
    elif metadata["architecture"] == "SensorNAF":
        from .unified_naf import SensorNAF

        model = SensorNAF()
    elif metadata["architecture"] == "FrameUnifiedGAT":
        from .unified_frame import FrameUnifiedGAT

        model = FrameUnifiedGAT(metadata.get("bottleneck", "attention"))
    else:
        model = UnifiedGAT(
            normalize=metadata.get("coordinates") == "noise-scaled",
            measured_flow=metadata.get("blind_geometry") == "bayer-gradients",
        )
    if "spectral_coordinates" in metadata:
        if metadata["architecture"] not in ("NativeFrameGAT", "CameraStemGAT") or metadata[
            "spectral_coordinates"
        ] not in ("linear-complement", "green-reference"):
            raise ValueError("Unknown unified spectral coordinates")
        from .spectral_coordinates import LinearSpectrumCoordinates

        model.spectral_coordinates = LinearSpectrumCoordinates(
            green_reference=metadata["spectral_coordinates"] == "green-reference"
        )
    if "phase_interpolation" in metadata:
        if metadata["phase_interpolation"] not in (
            "signed-green",
            "signed-green-censored",
        ) or metadata["architecture"] not in (
            "NativeFrameGAT",
            "CameraStemGAT",
            "FrameUnifiedGAT",
        ):
            raise ValueError("Unknown phase interpolation for this architecture")
        model.guided_rectification = metadata["phase_interpolation"]
    if "adc_projection" in metadata:
        if (
            metadata["architecture"] not in ("NativeFrameGAT", "CameraStemGAT")
            or metadata["adc_projection"] != "registered"
        ):
            raise ValueError("Unknown unified noiseless projection")
        model.project_noiseless = True
    if "read_likelihood" in metadata:
        if metadata["architecture"] not in ("NativeFrameGAT", "CameraStemGAT"):
            raise ValueError("The sub-black likelihood requires the native sensor-frame input")
        from .read_likelihood import ReadLikelihood

        model.read_likelihood = ReadLikelihood(**json.loads(metadata["read_likelihood"]))
    widths = {}
    if "residual_widths" in metadata:
        from .pretrained_rgb import ResidualBlock

        widths = json.loads(metadata["residual_widths"])
        channels = {"m_down1": 64, "m_up1": 64, "m_down2": 128, "m_up2": 128}
        if (
            metadata["architecture"] != "CameraStemGAT"
            or not isinstance(widths, dict)
            or not widths
            or any(k not in channels or type(w) is not int or not 0 < w <= channels[k]
                   for k, w in widths.items())
        ):
            raise ValueError("Invalid residual channel widths for the sensor-frame decoder")
        for stage_name, width in widths.items():
            stage = getattr(model.backbone, stage_name)
            for index, block in stage.named_children():
                if isinstance(block, ResidualBlock):
                    setattr(stage, index, ResidualBlock(channels[stage_name], width))
    if "optical_conditioning" in metadata:
        if (
            metadata["architecture"] != "CameraStemGAT"
            or metadata["optical_conditioning"] != "encoder-detail"
        ):
            raise ValueError("Unknown encoder optics conditioning")
        from .optical_conditioning import OpticalConditioning

        model.backbone.optical_conditioning = OpticalConditioning()
    if "optical_decoder" in metadata:
        if metadata["architecture"] != "CameraStemGAT" or metadata["optical_decoder"] != "preactivation":
            raise ValueError("Unknown PSF-conditioned decoder")
        from .optical_decoder import OpticalDecoder

        model.backbone.optical_decoder = OpticalDecoder(
            half_channels=widths.get("m_up2", 128), full_channels=widths.get("m_up1", 64)
        )
    if "optical_output" in metadata:
        if metadata["architecture"] != "CameraStemGAT":
            raise ValueError("Optical output kernels require the camera RGB stem")
        from .optical_output import OpticalOutputKernel

        model.backbone.optical_output = OpticalOutputKernel(
            model.backbone.m_tail.in_channels, metadata["optical_output"]
        )
    if "orientation_output" in metadata:
        if metadata["architecture"] != "CameraStemGAT" or metadata["orientation_output"] != "decoder":
            raise ValueError("Unknown spatial orientation output")
        from .orientation_output import install_orientation_output

        install_orientation_output(model)
    if "optical_presence" in metadata:
        if metadata["architecture"] != "CameraStemGAT":
            raise ValueError("Blind optical presence requires the calibrated camera lens encoder")
        from .optical_presence import OpticalPresence

        model.lens.presence = OpticalPresence(json.loads(metadata["optical_presence"]))
    if "psf_support_gain" in metadata:
        gain = float(metadata["psf_support_gain"])
        if "optical_conditioning" not in metadata or not 0 < gain < float("inf"):
            raise ValueError("Measured PSF support requires a positive encoder modulation gain")
        model.psf_support_gain = gain
    if "native_psf_strength" in metadata:
        strength = float(metadata["native_psf_strength"])
        if metadata["architecture"] != "CameraStemGAT" or not 0 < strength < float("inf"):
            raise ValueError("Native PSF conditioning requires a positive camera-stem strength")
        model.native_psf_strength = strength
    if "sensor_radiometry" in metadata:
        if metadata["architecture"] not in ("CameraStemGAT", "NativeSensorBackbone"):
            raise ValueError("The radiometric table requires the calibrated sensor projection")
        model.set_radiometry(json.loads(metadata["sensor_radiometry"]))
    if "electron_anchors" in metadata:
        if "sensor_radiometry" not in metadata:
            raise ValueError("The electronic pedestal calibration requires sensor radiometry")
        model.set_electron_anchors(json.loads(metadata["electron_anchors"]))
    if metadata.get("detector") == "learned-prox":
        if metadata["architecture"] not in ("SensorNAF", "PackedSensorNAF"):
            raise ValueError("The learned detector update requires a sensor proposal")
        from .detector_prox import DetectorProx

        model.detector_prox = DetectorProx()
    elif metadata.get("detector") not in (None, "gain"):
        raise ValueError("Unknown detector update")
    model.color_gate = metadata.get("color_gate", "two-sided")
    if model.color_gate not in ("two-sided", "positive", "green-consensus"):
        raise ValueError("Unknown color cross-spectrum gate")
    if metadata.get("anchor") == "variance-conditioned-malvar":
        from .noise_anchor import NoiseAnchor

        model.noise_anchor = NoiseAnchor()
    elif metadata.get("anchor") not in (None, "malvar"):
        raise ValueError("Unknown unified measurement anchor")
    if "native_student" in metadata:
        from .directional_nafnet import DirectionalNAFNet, shrink

        if not isinstance(model, DirectionalNAFNet):
            raise ValueError("Invalid compact NAFNet parent")
        shrink(model, json.loads(metadata["native_student"]))
    if "native_sensor_architecture" in metadata:
        from .sensor_architecture import configure_sensor

        if ("native_student" not in metadata or "native_pool_windows" in metadata
                or "native_stage_film" not in metadata):
            raise ValueError("Expected a sensor student with FiLM and implicit pooling")
        configure_sensor(model, json.loads(metadata["native_sensor_architecture"]))
    if "native_stage_film" in metadata:
        if "native_student" not in metadata or metadata["native_stage_film"] != "sensor-v1":
            raise ValueError("Unknown stage conditioning policy")
        model.enable_stage_film()
    if "native_tile_context" in metadata:
        from .naf_context import attach_context

        attach_context(model, metadata["native_tile_context"])
    if "native_pool_windows" in metadata:
        if "native_student" not in metadata:
            raise ValueError("Pooling metadata requires a directional student")
        model.set_pool_windows(json.loads(metadata["native_pool_windows"]))
    model.load_state_dict(load_file(path))
    model.to(device=device, memory_format=torch.channels_last).eval()
    policy = {
        "tile": 512,
        "overlap": 128,
        "batch_size": 2,
        "device": device,
        "precision": "float16" if device == "cuda" else "float32",
    }
    binding = {"loaded_sha256": digest, "step": int(metadata["step"])}
    if hasattr(model, "likelihood"):
        binding["read_likelihood"] = vars(model.likelihood)
    if fitted_head:
        binding.update(weights=metadata["weights"], output_fit_parent=metadata["output_fit_parent"])
    return model, binding, policy


def camera_prior(path, shape, policy="auto", *, camera=True):
    if policy not in {"auto", "embedded", "blind"}:
        raise ValueError("Unknown CA prior policy")
    if camera and policy != "blind":
        from .optical_calibration import embedded_field

        try:
            field, description = embedded_field(path, shape)
            return field, {"prior": "embedded", "source": description, "profile": vars(field)}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if policy == "embedded":
                raise ValueError(
                    f"Could not read an embedded lens prior from {path}: {error}"
                ) from error
    elif policy == "embedded":
        raise ValueError("An embedded lens prior requires a supported camera RAW")
    return None, {"prior": "blind", "profile": None}


def observation_prior(path, raw, pattern, shot, read, policy, *, camera, device, quality2=False):
    """Select an exposure-wide lens field before the image is tiled."""
    if quality2 and camera and policy == "auto":
        policy = "validated"
    if policy not in ("refined", "validated", "decentered"):
        return camera_prior(path, raw.shape, policy, camera=camera)

    from time import perf_counter

    from .lateral_ca import RadialCA
    from .radial_registration import refine_radial

    started = perf_counter()
    embedded, evidence = camera_prior(path, raw.shape, "auto", camera=camera)
    nominal = embedded or RadialCA((0, 1), (0, 0), (0, 0))
    field, fit = refine_radial(
        raw, pattern, nominal, shot, read, device=device, validate=policy == "validated"
    )
    # With no usable radial evidence, retain the model's usual blind/embedded behavior.
    rejected = fit.get("rejected_channels", ())
    supported = any(
        count >= 8 and channel not in rejected
        for channel, count in zip(("red", "blue"), fit["counts"], strict=True)
    )
    selected = field if supported else embedded
    comparison = {}
    if policy == "decentered":
        from .optical_calibration import capture_calibration

        if not camera:
            raise ValueError("Decentered calibration requires a camera RAW")
        candidate, diagnostics = capture_calibration(path, raw, pattern, shot, read, selected or nominal)
        comparison["decentered"] = diagnostics
        if any(diagnostics["decentered_selected"]):
            selected = candidate
            comparison["prior"] = "cross-validated decentered CFA fit"
    return selected, {
        "prior": "full-frame CFA fit" if supported else evidence["prior"],
        "nominal_source": evidence.get("source", "identity"),
        "exif_profile": evidence["profile"],
        "residual_fit": fit,
        "profile": vars(selected) if selected is not None else None,
        "calibration_seconds": perf_counter() - started,
        **comparison,
    }


def camera_blur(path, *, camera=True):
    if camera:
        from .optical_calibration import diffraction_sigma

        try:
            exif = json.loads(
                subprocess.check_output(
                    ["exiftool", "-n", "-j", "-Model", "-FNumber", str(path)], text=True, timeout=25
                )
            )[0]
            pitch, sigma = diffraction_sigma(exif.get("Model"), exif.get("FNumber"))
            if sigma is not None:
                return sigma, {
                    "source": "aperture and pixel pitch",
                    "pitch_um": pitch,
                    "f_number": exif["FNumber"],
                    "sigma_rgb_px": sigma,
                }
        except (ValueError, OSError, IndexError, subprocess.SubprocessError):
            pass
    return None, {"source": "internal estimate", "sigma_rgb_px": None}


def detector_cutoffs(metadata=None, *, black=0, white=65535):
    """Half-code lower edge of the first saturated code, in normalized Bayer phase order."""
    if metadata is None:
        return [1 - 0.5 / (white - black)] * 4
    adc = metadata.adc_white_level
    return [
        (min(w, adc) - b - 0.5) / (w - b) if adc and adc > b else 1 - 0.5 / (w - b)
        for b, w in zip(metadata.black_levels, metadata.white_levels, strict=True)
    ]
