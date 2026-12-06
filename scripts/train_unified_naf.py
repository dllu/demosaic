"""Train a standalone native-spectrum sensor restorer with masked paired and semantic supervision."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from demosaic.color import render
from demosaic.unified_gat import signed_gat
from demosaic.unified_naf import SensorNAF
from demosaic.unified_packed_naf import PackedSensorNAF
from fixed_qualitative import sha
from naf_sensor_training import SCHEDULE, TrainingBank, draw, flat_chroma, measured_loss
from train_unified_frame import DONOR
from train_unified_gat import objective
from unified_factorial_training import coherent_loss
from unified_frame_training import calibrate_adc, highlight_loss
from unified_wide_training import load_teachers, teach


def atomic(path, writer):
    temp = path.with_suffix(".tmp")
    writer(temp)
    os.replace(temp, path)


def teacher_backbone(quality):
    candidates = [
        m
        for m in quality.modules()
        if m.__class__.__name__ in ("DinoPyramidContext", "DinoPackedContext")
    ]
    if len(candidates) != 1:
        raise ValueError("Expected one frozen semantic encoder in the Quality teacher")
    return candidates[0]


def semantic_loss(latent, projector, context, b):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        target = render(b["target"], b["wb"], b["matrix"])
        channels = context.backbone(
            pixel_values=(target - context.mean) / context.std, output_hidden_states=True
        ).hidden_states
        # DINO's second ConvNeXt stage has stride eight.
        target = channels[2].float()
    projection = projector(latent.float())
    if projection.shape != target.shape:
        target = F.interpolate(
            target, size=projection.shape[-2:], mode="bilinear", align_corners=False
        )
    return (1 - F.cosine_similarity(projection, target, dim=1, eps=1e-6)).mean()


def loss_for(
    net,
    head,
    mentors,
    context,
    b,
    i,
    budget,
    gen,
    *,
    registered_blind=False,
    coupled_factorial=False,
    sensor_tails=None,
    repeat_photos=False,
    color_interventions=False,
    teacher_risk=False,
    projected_distillation=False,
    orientation_distillation=False,
    noise_floor_risk=False,
    block_color_risk=False,
    repeat_variance=False,
    calibrated_teacher_psf=False,
    physical_radiance_risk=False,
    independent_teacher=False,
    quality_fade=None,
    domain_step=None,
):
    slot = i if domain_step is None else domain_step
    cycle = SCHEDULE[slot % len(SCHEDULE)]
    # Alternate at the same within-cycle positions so both noise laws cover the same materials.
    coupled = coupled_factorial and cycle == "factorial" and (slot // len(SCHEDULE)) % 2 == 0
    if coupled:
        from coupled_sensor_training import coupled_observation

        b["raw"] = coupled_observation(b["detector_expectation"], b["shot"], b["read"], gen).clamp(
            -0.03, 1
        )
    differential = b.get("differential_photo", False)
    if sensor_tails is not None and not differential:
        sensor_tails.apply(b, gen)
    adc_span = calibrate_adc(
        b,
        gen,
        repeated=repeat_photos and not differential,
        repeats_per_scene=4 if differential else 1,
        states=8 if b.get("crossed_cfa") else 4 if cycle == "factorial" else 2 if b.get("optical_pair") else 1,
    )
    paired = cycle == "paired"
    partition = coupled and b.get("material_partition", False) and not b.get("translated_exposures")
    blind_pair = paired and registered_blind and (slot // 5) % 2 == 1
    if paired and not blind_pair:
        # Unlabeled paired RGB sites cannot supervise optics. Condition on camera-plane
        # measurements; no learned flow or PSF correction is applied on this training call.
        b["available"].fill_(1)
        b["blur_prior"].zero_()
    net.set_noise(b["shot"], b["read"])
    z, aux = net(
        b["raw"],
        None,
        b["colors"],
        b["wb"],
        b["matrix"],
        lens_offsets=b["field"],
        prior_present=b["available"],
        blur_sigma=b["blur_prior"],
        sensor_frame=b.get("sensor_frame"),
        frame_coefficients=b["raw"].new_zeros(len(b["raw"]), 2, 4)
        if paired and not blind_pair
        else None,
        saturation_cutoff=b["saturation_cutoff"],
        return_aux=True,
        return_gat=True,
        **({"return_band_terms": True} if partition else {}),
    )
    if paired:
        loss = measured_loss(z, b)
        if blind_pair:
            # These registered exposures share a lens image. Their supervised
            # restoration needs no additional deconvolution or relative displacement.
            loss += 0.25 * F.smooth_l1_loss(aux["blur"], torch.zeros_like(aux["blur"]), beta=0.15)
            loss += 0.5 * F.smooth_l1_loss(aux["field"], b["truth_field"], beta=0.3)
    else:
        loss = objective(z, aux, b, i, 0) + 0.55 * highlight_loss(z, b)
        if b.get("crossed_cfa"):
            from cfa_repeat_training import phase_and_repeat_loss

            prediction = signed_gat(z, b["shot"], b["read"], inverse=True)
            return loss + phase_and_repeat_loss(prediction, b)
        if b.get("optical_pair"):
            from paired_optical_training import calibrated_psf_response, optical_pair_risk

            if b.get("shared_psf"):
                loss += 6 * calibrated_psf_response(z, b)
                if b.get("optical_profiles"):
                    from paired_optical_training import optical_profile_risk

                    loss += optical_profile_risk(z, b)
            else:
                loss += 2 * optical_pair_risk(z, b)
            if b.get("optical_envelope"):
                from paired_optical_training import optical_envelope_risk

                loss += 2 * optical_envelope_risk(z, b)
        if repeat_photos:
            from training_photo_risk import repeat_risk

            loss = loss + 1.5 * repeat_risk(z, b)
            if "exposure_ratio" in b:
                from training_photo_risk import bracket_risk

                loss += bracket_risk(z, b)
        if b.get("translated_exposures"):
            from phase_exposure_training import phase_response

            loss += 4 * phase_response(z, b)
        elif cycle == "factorial":
            loss = loss + 4 * coherent_loss(z, b)
            if coupled:
                from coupled_sensor_training import intervention_loss

                loss += 2 * intervention_loss(z, b)
                if partition:
                    from material_partition_training import material_partition_loss

                    loss += 2 * material_partition_loss(aux, b)
                if color_interventions:
                    from coupled_sensor_training import chromatic_transfer_loss

                    loss += 2 * chromatic_transfer_loss(z, b)
                if "unobstructed_opacity" in b:
                    from coupled_sensor_training import occluded_transfer_loss

                    loss += 2 * occluded_transfer_loss(z, b)
                if b.get("material_shape"):
                    from coupled_sensor_training import material_shape_risk

                    loss += 2 * material_shape_risk(z, b)
        if cycle == "flat":
            loss = loss + 1.25 * flat_chroma(z, b)
    if physical_radiance_risk and b["domain"] in ("paired", "native", "photo"):
        from physical_radiance_training import camera_mean_loss

        loss += camera_mean_loss(z, b)
    distill = cycle in ("paired", "photo", "optical", "factorial") and i % 3 == 0
    fading = quality_fade is not None and cycle in ("paired", "photo")
    imitation = 1.0
    if fading:
        from radiance_distillation import imitation_weight

        imitation = imitation_weight(i, quality_fade)
        distill = distill and imitation > 0
    compare = teacher_risk and cycle in ("paired", "photo", "camera", "optical")
    if b.get("shared_psf"):
        # Both exact optical targets are available. A teacher lacking the correct
        # conditional response would give the same answer for both exposures.
        distill = compare = False
    teacher_view = b
    if independent_teacher and (distill or (cycle == "optical" and "frame" in mentors)):
        from independent_teacher_training import independent_observation

        teacher_view = independent_observation(b, adc_span, gen, sensor_tails)
    if cycle == "optical" and "frame" in mentors:
        from calibrated_frame_teacher import frame_target, frame_teacher_loss

        frame = frame_target(mentors["frame"], teacher_view)
        loss += (0.4 + 0.35 * (1 - i / budget)) * frame_teacher_loss(z, frame, b)

    def predict_teacher(view):
        opt = cycle in ("optical", "factorial")
        if orientation_distillation and distill:
            from orientation_distillation import orientation_teacher

            return orientation_teacher(
                mentors["optical" if opt else "quality"],
                view,
                optical=opt,
                calibrated_psf=calibrated_teacher_psf,
                seed=i // 3 + slot // len(SCHEDULE),
            )
        return teach(
            mentors["optical" if opt else "quality"], view,
            optical=opt, calibrated_psf=calibrated_teacher_psf,
        )

    if compare or (distill and teacher_view is b):
        teacher = predict_teacher(b)
    if compare:
        from training_photo_risk import relative_reconstruction_risk

        loss += 3 * relative_reconstruction_risk(
            z, teacher, b, noise_floor=noise_floor_risk, block_color=block_color_risk
        )
    if repeat_variance and repeat_photos and "exposure_ratio" not in b:
        from training_photo_risk import repeat_variance_risk

        loss += repeat_variance_risk(z, teacher, b)
    if differential:
        from differential_photo_training import photographed_contrast_risk

        loss += 2 * photographed_contrast_risk(z, b)
    if b.get("paired_read") or differential:
        from training_photo_risk import read_response_risk

        loss += 2 * read_response_risk(z, teacher, b)
    if distill:
        if teacher_view is not b:
            teacher = predict_teacher(teacher_view)
        teacher = signed_gat(teacher, b["shot"], b["read"])
        scale = 0.004 + 0.24 * b["shot"].sqrt()
        if fading:
            from radiance_distillation import supported_teacher_sites

            valid = supported_teacher_sites(b)
        if projected_distillation:
            from projected_distillation import projected_teacher_loss

            penalty = projected_teacher_loss(z, teacher, dict(b, mask=valid) if fading else b)
        elif fading:
            from radiance_distillation import masked_imitation

            penalty = masked_imitation(z, teacher, valid, scale)
        else:
            diff = (z - teacher)[..., 8:-8, 8:-8]
            penalty = torch.log1p(diff.square().mean((1, 2, 3)) / scale.square()).mean()
        loss += imitation * (0.4 + 0.35 * (1 - i / budget)) * penalty
    if cycle in ("photo", "camera") and i % 3 == 1:
        loss = loss + 0.15 * semantic_loss(aux["latent"], head, context, b)
    return loss


def optical_parameter_group(optimizer, model, ratio):
    # Large physical parameter changes are measured in pixels or log optical gain.
    # Their step size can differ from the convolution weights in the same decoder.
    special = {id(p) for p in model.spectral_coordinates.parameters()}
    special.update((id(model.lens.displacement_gain), id(model.lens.log_blur_gain)))
    for name in ("optical_conditioning", "optical_output", "optical_decoder"):
        module = getattr(model.backbone, name, None)
        if module is not None:
            special.update(id(p) for p in module.parameters())
    group = optimizer.param_groups[0]
    base, physical = [], []
    for param in group["params"]:
        (physical if id(param) in special else base).append(param)
    if len(physical) != len(special):
        raise ValueError("Missing physical coefficients in optimizer")
    group["params"] = base
    optimizer.add_param_group({"params": physical, "lr": group["lr"] * ratio})


def training_slot(step, accumulation_index, ordinary_batches):
    """Pair the original schedule with an independent ordinary-photo or camera draw."""
    if not ordinary_batches or accumulation_index % 2 == 0:
        return step
    # Use disjoint shard positions and cycle through domains independently of the main draw.
    slots = (1, 0, 2, 6, 5, 9, 7, 13)
    return (8191 + step // len(slots)) * len(SCHEDULE) + slots[step % len(slots)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--until", type=int)
    ap.add_argument(
        "--exposure-brackets",
        action="store_true",
        help="Train on calibrated exposure ratios on half the ordinary repeat batches",
    )
    ap.add_argument(
        "--differential-photos",
        action="store_true",
        help="Cross two signed changes in photographed detail with two reads of shared photons",
    )
    ap.add_argument(
        "--woven-materials",
        action="store_true",
        help="Render shaded, interleaved cylinders on half the generated mesh draws",
    )
    ap.add_argument(
        "--material-shape",
        action="store_true",
        help="Fit signed radiance across wire crests and cell interiors on coupled material observations",
    )
    ap.add_argument(
        "--shared-psf",
        action="store_true",
        help="Pair identical detector measurements with two physically compatible supplied PSFs",
    )
    ap.add_argument(
        "--crossed-cfa",
        action="store_true",
        help="Measure phase-dependent demosaic bias on two independent readouts of all four CFA patterns",
    )
    ap.add_argument(
        "--circular-pupil",
        action="store_true",
        help="Use wavelength-scaled circular apertures on two thirds of shared PSF pairs and FWHM-matched Gaussians on the rest",
    )
    ap.add_argument(
        "--shaded-optics",
        action="store_true",
        help="Include shaded boundaries in the paired optical exposures and supervise their shoulders",
    )
    ap.add_argument(
        "--optical-conditioning",
        action="store_true",
        help="Condition the encoder detail at two scales on native lens displacement and PSF",
    )
    ap.add_argument(
        "--paired-optics",
        action="store_true",
        help="Expose one latent photographic crop to ideal and aberrated optics before Bayer integration",
    )
    ap.add_argument(
        "--ordinary-batches",
        action="store_true",
        help="Use half of every effective batch for independent ordinary photo and camera risk",
    )
    ap.add_argument(
        "--optics-lr-ratio",
        type=float,
        default=1,
        help="Relative AdamW rate for lens calibration and measured carrier parameters",
    )
    ap.add_argument(
        "--optical-output", choices=("uniform", "measured"),
        help="Condition the existing RGB convolution on supplied lens blur",
    )
    ap.add_argument("--optical-output-init", type=Path, help="Parent-bound fitted output kernel")
    ap.add_argument("--benchmark", type=int)
    ap.add_argument(
        "--material-partition", action="store_true",
        help="Supervise the signed residual and measured carrier separately on finite strands",
    )
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--data", type=Path, default=Path(".cache/unified-v10/data"))
    ap.add_argument(
        "--camera-sources",
        type=Path,
        help="Draw fresh patches from reviewed source arrays and camera metadata",
    )
    ap.add_argument("--photos", type=Path, default=Path(".cache/unified-gat-v1/compact-bank2"))
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument(
        "--packed",
        action="store_true",
        help="Rearrange the shared native features into four phases before the NAF encoder",
    )
    ap.add_argument(
        "--pixelshift", type=Path, help="Admitted training split of the four-shot Sony bank"
    )
    ap.add_argument(
        "--registered-blind",
        action="store_true",
        help="Also supervise the blind sensor-plane response on registered camera pairs",
    )
    ap.add_argument(
        "--branch-state",
        type=Path,
        help="Fork a verified optimizer, EMA and model state into a new recipe",
    )
    ap.add_argument("--initial-decoder", type=Path, help="Standalone calibrated EMA used to initialize fresh Adam moments")
    ap.add_argument("--initial-decoder-sha256", help="Expected digest of the standalone initialization")
    ap.add_argument("--branch-sha256", help="Expected digest of the source optimizer state")
    ap.add_argument(
        "--psf-channel-init",
        type=Path,
        help="Calibrated PSF input columns for the optical encoder at the fork",
    )
    ap.add_argument("--psf-channel-sha256", help="Expected digest of the PSF initialization")
    ap.add_argument(
        "--psf-support-gain",
        type=float,
        help="Scale optical modulation by local Bayer signal above the noise floor",
    )
    ap.add_argument(
        "--native-psf-strength",
        type=float,
        help="Condition native encoder slopes on the supplied PSF and uncensored Bayer evidence",
    )
    ap.add_argument(
        "--optical-profiles",
        action="store_true",
        help="Match reversals of true optical profiles on identical detector inputs",
    )
    ap.add_argument(
        "--paired-read",
        action="store_true",
        help="Supervise electronic noise separately on matched photon exposures",
    )
    ap.add_argument(
        "--noise-anchor",
        action="store_true",
        help="Noise-adaptive linear MMSE bands in the signed-GAT input anchor",
    )
    ap.add_argument(
        "--warm-frame",
        action="store_true",
        help="Initialize the complete DRUNet from the packaged 64k attention checkpoint and expand its native stem",
    )
    ap.add_argument(
        "--spectral-step-ratio",
        type=float,
        default=1.0,
        help="Relative update scale for the nine new input channels of the attention warm start",
    )
    ap.add_argument(
        "--coupled-factorial",
        action="store_true",
        help="Match photons outside the changed material and supervise its finite response",
    )
    ap.add_argument(
        "--detector-prox",
        action="store_true",
        help="Learn a spatial update from the censored, whitened forward residual",
    )
    ap.add_argument(
        "--color-gate", choices=("two-sided", "positive", "green-consensus"), default="two-sided"
    )
    ap.add_argument(
        "--photographic-materials",
        type=Path,
        help="Wide native-resolution training bank for finite texture interventions",
    )
    ap.add_argument(
        "--guided-rectification",
        action="store_true",
        help="Interpolate signed color differences at displaced detector sites",
    )
    ap.add_argument(
        "--warm-camera",
        action="store_true",
        help="Initialize the complete native trunk and sensor measurement projection from Quality",
    )
    ap.add_argument(
        "--registered-adc",
        action="store_true",
        help="Use the calibrated optical residual on noise-free predictions",
    )
    ap.add_argument(
        "--coherent-coordinates",
        action="store_true",
        help="Split the Bayer exposure into locally confirmed periodic radiance and its complement before the unified backbone",
    )
    ap.add_argument(
        "--repeat-photo-risk",
        action="store_true",
        help="Train on independent sensor repeats of ordinary photographs with camera-linear and rendered risk",
    )
    ap.add_argument(
        "--color-interventions",
        action="store_true",
        help="Train signed cross-channel responses on independently colored finite materials",
    )
    ap.add_argument(
        "--repeat-variance",
        action="store_true",
        help="Constrain the independent camera-linear noise response on paired ordinary exposures",
    )
    ap.add_argument(
        "--block-color-risk",
        action="store_true",
        help="Emphasize broad signed color errors on the independently registered or exact target",
    )
    ap.add_argument(
        "--noise-floor-risk",
        action="store_true",
        help="Use the photon and read variance of the local mean in the teacher comparison",
    )
    ap.add_argument(
        "--phase-exposures",
        action="store_true",
        help="Translate the same photographed surface by half a sensor pixel along each axis",
    )
    ap.add_argument(
        "--continuous-noise",
        action="store_true",
        help="Independently sample sensor gain and read electrons on simulated photo, native and flat exposures",
    )
    ap.add_argument(
        "--calibrated-teacher-psf",
        action="store_true",
        help="Give the optical teacher the simulated per-channel excess blur in native pixels",
    )
    ap.add_argument(
        "--wide-read", action="store_true",
        help="Sample 0.5–12 input-referred read electrons log-uniformly on continuous noise draws",
    )
    ap.add_argument(
        "--quality-fade", nargs=2, type=int, metavar=("START", "END"),
        help="Exclude clipped or out-of-gamut blocks and anneal direct Quality imitation to zero",
    )
    ap.add_argument(
        "--frame-optical-teacher",
        action="store_true",
        help="Distill calibrated native detail and paired PSF response on optical training data",
    )
    ap.add_argument(
        "--orientation-distillation",
        action="store_true",
        help="Use four registered Bayer orientations for training distillation",
    )
    ap.add_argument(
        "--projected-distillation",
        action="store_true",
        help="Fit local teacher correction amplitudes to observed native target sites",
    )
    ap.add_argument(
        "--teacher-risk",
        action="store_true",
        help="Emphasize local exact or masked CFA target error relative to the matched teacher",
    )
    ap.add_argument(
        "--material-context",
        type=int,
        help="Native field size of one of the two finite-material batches in each cycle",
    )
    ap.add_argument("--peak-lr", type=float, help="Peak AdamW learning rate before cosine decay")
    ap.add_argument("--max-grad-norm", type=float, default=2.0)
    ap.add_argument(
        "--snapshot-every",
        type=int,
        default=2500,
        help="Save intermediate EMA measurements at this multiple of 500 updates",
    )
    ap.add_argument(
        "--electron-origin",
        action="store_true",
        help="Transport the calibrated signed-GAT coordinates across electronic read-noise levels",
    )
    ap.add_argument(
        "--sensor-radiometry",
        type=Path,
        help="Admitted training-camera calibration for exposure-independent GAT coordinates",
    )
    ap.add_argument(
        "--sensor-tails",
        type=Path,
        help="Signed dark-site tail calibration fitted on the paired training bank",
    )
    ap.add_argument(
        "--read-likelihood",
        action="store_true",
        help="Marginalize sub-black outliers at the detector input",
    )
    ap.add_argument(
        "--independent-occlusions",
        action="store_true",
        help="Train independent material endpoints and penalize their directional continuation",
    )
    ap.add_argument(
        "--balance-tasks",
        action="store_true",
        help="Give the ordinary and physics microbatches equal norm in Adam's metric",
    )
    ap.add_argument(
        "--decoder-hint",
        action="store_true",
        help="Distill spatial detail and calibrated optical response inside the existing decoder",
    )
    ap.add_argument(
        "--physical-radiance-risk",
        action="store_true",
        help="Estimate mean linear radiance with calibrated shot/read curvature",
    )
    ap.add_argument(
        "--independent-teacher", action="store_true",
        help="Use a fresh same-exposure photon and ADC readout for synthetic distillation targets",
    )
    a = ap.parse_args()
    if a.wide_read and not a.continuous_noise:
        ap.error("--wide-read requires --continuous-noise")
    if a.quality_fade and not 0 <= a.quality_fade[0] < a.quality_fade[1]:
        ap.error("--quality-fade needs two increasing nonnegative update numbers")
    if a.decoder_hint and not (a.frame_optical_teacher and a.teacher_risk and (a.packed or a.warm_camera or a.warm_frame)):
        ap.error("--decoder-hint requires a half-resolution decoder, teacher risk and the calibrated frame teacher")
    if a.repeat_variance and not (a.teacher_risk and a.repeat_photo_risk):
        ap.error("--repeat-variance requires --teacher-risk and --repeat-photo-risk")
    if a.differential_photos and (
        not a.teacher_risk or not a.repeat_photo_risk or a.microbatch % 4
    ):
        ap.error("--differential-photos needs teacher risk, repeat photos and complete quartets")
    if a.paired_read and not (a.teacher_risk and a.repeat_photo_risk):
        ap.error("--paired-read requires --teacher-risk and --repeat-photo-risk")
    if a.block_color_risk and not a.teacher_risk:
        ap.error("--block-color-risk requires --teacher-risk")
    if a.noise_floor_risk and not a.teacher_risk:
        ap.error("--noise-floor-risk requires --teacher-risk")
    if a.exposure_brackets and not a.repeat_photo_risk:
        ap.error("Exposure bracketing requires independent repeat-photo supervision")
    if a.material_shape and not a.coupled_factorial:
        ap.error("Material shape supervision needs coupled detector observations")
    if a.material_partition and not a.coupled_factorial:
        ap.error("Material partition supervision requires coupled finite material exposures")
    if a.shared_psf and not a.paired_optics:
        ap.error("--shared-psf requires --paired-optics")
    if a.circular_pupil and not a.shared_psf:
        ap.error("--circular-pupil requires --shared-psf")
    if a.crossed_cfa and (a.microbatch % 8 or not a.circular_pupil):
        ap.error("--crossed-cfa requires a multiple of eight observations per microbatch and --circular-pupil")
    if a.shaded_optics and not a.paired_optics:
        ap.error("Shaded material training requires the paired optical simulator")
    if a.optical_conditioning and not (
        a.warm_camera and a.paired_optics and a.optics_lr_ratio != 1
    ):
        ap.error(
            "Encoder conditioning uses the camera donor, paired optics and a physical LR group"
        )
    if a.guided_rectification and not (a.warm_camera or a.warm_frame):
        ap.error("Guided phase interpolation requires a native sensor-frame model")
    if a.balance_tasks and (not a.ordinary_batches or a.batch != 2 * a.microbatch):
        ap.error("Task balancing requires one ordinary and one physics microbatch per update")
    if a.independent_occlusions and not a.coupled_factorial:
        ap.error("Occlusion transfer requires matched photon draws (--coupled-factorial)")
    if a.read_likelihood and not (a.sensor_tails and (a.warm_camera or a.warm_frame)):
        ap.error(
            "--read-likelihood requires the training-bank sensor tails and a native sensor-frame stem"
        )
    if a.material_context is not None and (a.material_context < a.tile or a.material_context % 16):
        ap.error("Material context must be a multiple of 16 and at least the ordinary patch size")
    if a.color_interventions and not a.coupled_factorial:
        ap.error("--color-interventions requires --coupled-factorial")
    if a.ordinary_batches and (a.batch // a.microbatch) % 2:
        ap.error("Ordinary batches require an even number of accumulation steps")
    if not (1 <= a.optics_lr_ratio <= 200) or (
        a.optics_lr_ratio != 1 and not (a.warm_camera and a.coherent_coordinates)
    ):
        ap.error("Optics LR scaling requires the camera donor with registered spectral coordinates")
    if a.paired_optics and a.microbatch % 2:
        ap.error("Paired optics requires an even microbatch")
    if a.repeat_photo_risk and a.microbatch % 2:
        ap.error("Independent photographic repeats require an even microbatch")
    if a.coherent_coordinates and not (a.warm_frame or a.warm_camera):
        ap.error("Coherent exposure coordinates require a native DRUNet stem")
    if a.registered_adc and not (a.warm_camera or a.warm_frame):
        ap.error("Registered ADC projection requires a native DRUNet stem")
    if a.sensor_radiometry and not a.warm_camera:
        ap.error("Use the camera-initialized sensor stem with a radiometry calibration")
    if a.electron_origin and not a.sensor_radiometry:
        ap.error("The electronic pedestal calibration requires --sensor-radiometry")
    if a.snapshot_every < 500 or a.snapshot_every % 500:
        ap.error("The EMA snapshot interval must be a positive multiple of 500")
    if a.peak_lr is None:
        a.peak_lr = 2e-5 if a.warm_frame or a.warm_camera else 3e-4
    if not (0 < a.peak_lr <= 0.01 and 0 < a.max_grad_norm < float("inf")):
        ap.error("Choose a positive finite clipping norm and an AdamW peak rate in (0,0.01]")
    if a.warm_camera and (a.warm_frame or a.packed or a.noise_anchor or a.detector_prox):
        ap.error("Select one restoration backbone and its compatible anchor")
    if a.detector_prox and a.warm_frame:
        ap.error("The NAF detector proposal is required for the spatial residual update")
    if not 1 <= a.spectral_step_ratio <= 64 or (
        a.spectral_step_ratio != 1 and not (a.warm_frame or a.warm_camera)
    ):
        ap.error("A spectral update ratio in [1,64] applies only to the native attention stem")
    if a.warm_frame and (a.packed or a.noise_anchor):
        ap.error("--warm-frame uses the 64k attention weights and their original signed-GAT skip")
    if bool(a.initial_decoder) != bool(a.initial_decoder_sha256):
        ap.error("Supply the standalone decoder and its digest together")
    if a.initial_decoder and (a.branch_state or not a.warm_camera):
        ap.error("Standalone initialization requires a camera decoder and a fresh optimizer")
    if bool(a.branch_state) != bool(a.branch_sha256):
        ap.error("Bind --branch-state to its --branch-sha256")
    if a.psf_support_gain is not None and not (
        a.optical_conditioning and 0 < a.psf_support_gain < float("inf")
    ):
        ap.error("Measured PSF support requires optical conditioning and a positive finite gain")
    if a.native_psf_strength is not None and not (
        a.warm_camera and 0 < a.native_psf_strength < float("inf")
    ):
        ap.error("Native PSF conditioning requires the camera stem and a positive finite strength")
    if a.optical_output and not a.warm_camera:
        ap.error("The PSF output kernel uses the RGB camera stem")
    if a.optical_output_init and not (a.optical_output and a.branch_state):
        ap.error("A fitted PSF output kernel needs its mode and parent optimizer state")
    if a.optical_profiles and not a.shared_psf:
        ap.error("--optical-profiles requires --shared-psf")
    if bool(a.psf_channel_init) != bool(a.psf_channel_sha256) or (
        a.psf_channel_init and not (a.optical_conditioning and a.branch_state)
    ):
        ap.error("PSF initialization needs its digest and an optical-encoder branch state")
    if (
        a.batch % a.microbatch
        or a.microbatch % 4
        or not 0 < (a.benchmark or a.until or a.steps) <= a.steps
    ):
        ap.error("Use multiples of four for accumulation and a positive training horizon")
    torch.manual_seed(650921)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    banks = {k: TrainingBank(a.data / k) for k in ("paired", "native")}
    banks["photo"] = TrainingBank(a.photos, "bank.json")
    if a.pixelshift:
        from pixelshift_training import PixelShiftBank

        banks["pixelshift"] = PixelShiftBank(a.pixelshift)
    sensor_tails = None
    if a.sensor_tails:
        from sensor_tail_training import SensorTailCalibration

        tail_fit = json.loads(a.sensor_tails.read_text())
        if tail_fit["training_index"] != banks["paired"].index_sha:
            raise ValueError("Dark detector tails use a different paired training bank")
        sensor_tails = SensorTailCalibration(tail_fit, "cuda")
    if a.warm_camera:
        from demosaic.unified_camera_stem import CameraStemGAT

        net = CameraStemGAT()
    elif a.warm_frame:
        from demosaic.unified_native_frame import NativeFrameGAT

        net = NativeFrameGAT()
    else:
        net = PackedSensorNAF() if a.packed else SensorNAF()
    net.color_gate = a.color_gate
    if a.detector_prox:
        from demosaic.detector_prox import DetectorProx

        net.detector_prox = DetectorProx()
    net = net.cuda().to(memory_format=torch.channels_last)
    if a.noise_anchor:
        from demosaic.noise_anchor import NoiseAnchor

        net.noise_anchor = NoiseAnchor().cuda()
    radiometry = {}
    if a.sensor_radiometry:
        calibrated = json.loads(a.sensor_radiometry.read_text())
        if calibrated["banks"] != {k: banks[k].index_sha for k in ("photo", "paired", "native")}:
            raise ValueError("Exposure calibration uses different training inputs")
        knots = [[v[k] for k in ("noise", "offset", "span")] for v in calibrated["knots"]]
        net.set_radiometry(knots)
        radiometry = {
            "sensor_radiometry": json.dumps(knots),
            "sensor_radiometry_sha256": sha(a.sensor_radiometry),
        }
        if a.electron_origin:
            from train_spectral_ca import PROFILES

            net.set_electron_anchors(PROFILES[1:])
            radiometry["electron_anchors"] = json.dumps(PROFILES[1:])
    if a.read_likelihood:
        from dataclasses import asdict

        from sensor_tail_training import fit_read_likelihood

        net.read_likelihood = fit_read_likelihood(tail_fit)
        radiometry["read_likelihood"] = json.dumps(asdict(net.read_likelihood), sort_keys=True)
    if a.registered_adc:
        net.project_noiseless = True
        radiometry["adc_projection"] = "registered"
    architecture = type(net).__name__
    parent = Path("src/demosaic/weights/unified-gat-frame.safetensors")
    if sha(parent) != "e5919cb653d15a893094201e0de126487fd7f6028a2a9fb12f5eca64d75c6c53":
        raise ValueError("Unexpected geometry donor")
    if a.warm_camera:
        from demosaic.release_models import checkpoint_path

        camera_weights = checkpoint_path("quality")
        if sha(camera_weights) != DONOR:
            raise ValueError("Unexpected RGB camera projection donor")
        net.initialize_donors(load_file(camera_weights), load_file(parent))
    elif a.warm_frame:
        net.initialize_attention(load_file(parent))
    else:
        lens = {
            k.removeprefix("lens."): v
            for k, v in load_file(parent).items()
            if k.startswith("lens.")
        }
        net.lens.load_state_dict(lens)
    if a.coherent_coordinates:
        from demosaic.spectral_coordinates import LinearSpectrumCoordinates

        spectral_donor = Path("src/demosaic/weights/spectral-ca-optical-joint.safetensors")
        if (
            sha(spectral_donor)
            != "9e4d1a551566b1cd1467dc25426bd9cfff99443c9173790727b88805aab3ef79"
        ):
            raise ValueError("Unexpected spectral measurement donor")
        net.spectral_coordinates = LinearSpectrumCoordinates(green_reference=True).cuda()
        with torch.no_grad():
            net.spectral_coordinates.parameters_raw.copy_(
                load_file(spectral_donor)["measurements.parameters_raw"]
            )
            net.spectral_coordinates.parameters_raw[:2].zero_()
        radiometry["spectral_coordinates"] = "green-reference"
        radiometry["spectral_donor"] = sha(spectral_donor)
    if a.optical_conditioning:
        from demosaic.optical_conditioning import OpticalConditioning

        net.backbone.optical_conditioning = (
            OpticalConditioning().cuda().to(memory_format=torch.channels_last)
        )
        radiometry["optical_conditioning"] = "encoder-detail"
        if a.psf_support_gain is not None:
            net.psf_support_gain = a.psf_support_gain
            radiometry["psf_support_gain"] = str(a.psf_support_gain)
    if a.native_psf_strength is not None:
        net.native_psf_strength = a.native_psf_strength
        radiometry["native_psf_strength"] = str(a.native_psf_strength)
    if a.guided_rectification:
        net.guided_rectification = "signed-green-censored"
        radiometry["phase_interpolation"] = net.guided_rectification
    if a.optical_output:
        from demosaic.optical_output import OpticalOutputKernel

        net.backbone.optical_output = OpticalOutputKernel(
            net.backbone.m_tail.in_channels, a.optical_output
        ).cuda()
        radiometry["optical_output"] = a.optical_output
        if a.optical_output_init:
            from safetensors import safe_open

            with safe_open(a.optical_output_init, framework="pt") as f:
                meta = f.metadata() or {}
                if meta.get("parent_state_sha256") != a.branch_sha256 or meta.get("mode") != a.optical_output:
                    raise ValueError("Fitted PSF kernel belongs to another parent or conditioning mode")
                coefficients = f.get_tensor("coefficients")
            parameter = net.backbone.optical_output.coefficients
            if coefficients.shape != parameter.shape or not coefficients.isfinite().all():
                raise ValueError("Invalid fitted output coefficients")
            with torch.no_grad():
                parameter.copy_(coefficients)
    if a.initial_decoder:
        from decoder_warm_start import initialize_decoder

        radiometry.update(initialize_decoder(
            net, a.initial_decoder, a.initial_decoder_sha256, radiometry,
            dict(architecture=architecture, color_gate=a.color_gate,
                 anchor="variance-conditioned-malvar" if a.noise_anchor else "malvar",
                 detector="learned-prox" if a.detector_prox else "gain"),
        ))
    if a.material_partition and not getattr(getattr(net, "spectral_coordinates", None), "orientation_output", False):
        ap.error("Material partition supervision requires a decoder initialized with directional outputs")
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    mentors = load_teachers()
    if a.frame_optical_teacher:
        from demosaic.restore import load_mode

        mentors["frame"] = load_mode("unified", parent, sha(parent))[0].eval().requires_grad_(False)
    step_loss = loss_for
    if a.decoder_hint:
        from decoder_hint_training import distilled_loss

        step_loss = distilled_loss(loss_for, net, mentors)
    context = teacher_backbone(mentors["quality"])
    output_width = context.backbone.config.hidden_sizes[1]
    head = torch.nn.Conv2d(512 if a.warm_frame or a.warm_camera else 384, output_width, 1).cuda()
    # Legacy Adam slots end with the training-only semantic head. Append new
    # proximal slots after it so each inherited moment keeps its original owner.
    additions = (
        "detector_prox.", "spectral_coordinates.", "backbone.optical_conditioning.",
        "backbone.optical_output.",
    )
    params = [v for key, v in net.named_parameters() if not key.startswith(additions)]
    params.extend(head.parameters())
    if a.detector_prox:
        params.extend(net.detector_prox.parameters())
    if a.coherent_coordinates:
        params.extend(net.spectral_coordinates.parameters())
    if a.optical_conditioning:
        params.extend(net.backbone.optical_conditioning.parameters())
    if a.optical_output:
        params.extend(net.backbone.optical_output.parameters())
    opt = torch.optim.AdamW(params, lr=0.0003, weight_decay=1e-4, fused=True)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    model_source = source.parent / "src/demosaic"
    binding = dict(
        architecture=architecture,
        **radiometry,
        peak_lr=a.peak_lr,
        max_grad_norm=a.max_grad_norm,
        color_gate=a.color_gate,
        detector="learned-prox" if a.detector_prox else "gain",
        steps=a.steps,
        batch=a.batch,
        microbatch=a.microbatch,
        tile=a.tile,
        photo=banks["photo"].index_sha,
        paired=banks["paired"].index_sha,
        native=banks["native"].index_sha,
        teacher=DONOR,
        geometry=sha(parent),
        sources={
            p.name: sha(p)
            for p in (
                Path(__file__),
                source / "naf_sensor_training.py",
                source / "spectral_stem_training.py",
                model_source / "unified_naf.py",
                model_source / "unified_packed_naf.py",
                model_source / "frame_geometry.py",
                model_source / "unified_frame.py",
                model_source / "native_spectrum.py",
                source / "train_unified_gat.py",
                source / "unified_factorial_training.py",
                source / "unified_frame_training.py",
                source / "unified_training_data.py",
                source / "unified_wide_training.py",
                model_source / "sensor_optics.py",
                source / "unified_training_optics.py",
                model_source / "bayer_geometry.py",
                model_source / "unified_gat.py",
                model_source / "ca_optics.py",
            )
        },
    )
    if a.initial_decoder:
        binding["initial_decoder_sha256"] = a.initial_decoder_sha256
        for p in (source / "decoder_warm_start.py", model_source / "optical_decoder.py",
                  model_source / "orientation_output.py", model_source / "spectral_coordinates.py",
                  model_source / "spectral_ca.py", model_source / "pretrained_rgb.py"):
            binding["sources"][p.name] = sha(p)
    if a.sensor_tails:
        binding["sensor_tail_calibration"] = sha(a.sensor_tails)
        binding["sources"]["sensor_tail_training.py"] = sha(source / "sensor_tail_training.py")
    if a.continuous_noise:
        binding["continuous_noise"] = (
            "log-stratified shot and log-uniform 0.5–12 read electrons" if a.wide_read
            else "log-stratified shot and independent 0.7–5 read electrons"
        )
        binding["sources"]["train_spectral_ca.py"] = sha(source / "train_spectral_ca.py")
    if a.quality_fade:
        binding["quality_imitation_fade"] = a.quality_fade
        binding["sources"]["radiance_distillation.py"] = sha(source / "radiance_distillation.py")
    if a.exposure_brackets:
        binding["exposure_brackets"] = True
    if a.differential_photos:
        binding["differential_photos"] = "paired signed photographic contrast and electronic read"
        binding["sources"]["differential_photo_training.py"] = sha(source / "differential_photo_training.py")
    if a.crossed_cfa:
        binding["crossed_cfa"] = "four physical Bayer patterns with two independent readouts"
        binding["sources"]["cfa_repeat_training.py"] = sha(source / "cfa_repeat_training.py")
    if a.woven_materials:
        binding["woven_materials"] = "four-times-sampled round strands with independent occlusions"
        binding["sources"]["woven_material_training.py"] = sha(source / "woven_material_training.py")
    if a.material_shape:
        binding["material_shape"] = True
    if a.material_partition:
        binding["material_partition"] = "signed within-channel response and separate exterior energy"
        binding["sources"]["material_partition_training.py"] = sha(source / "material_partition_training.py")
    if a.phase_exposures:
        if not a.photographic_materials:
            raise ValueError("Subpixel exposure training requires photographed surfaces")
        binding["phase_exposures"] = "four half-pixel translations, shared detector grid"
        binding["sources"]["phase_exposure_training.py"] = sha(
            source / "phase_exposure_training.py"
        )
    if a.photographic_materials:
        selection = json.loads((a.photographic_materials / "index.json").read_text())
        if (
            selection["bank"] != banks["photo"].index_sha
            or sha(a.photographic_materials / "sources.json") != selection["sources_sha256"]
        ):
            raise ValueError(
                "Photographic materials use a different training bank or source selection"
            )
        banks["surfaces"] = TrainingBank(a.photographic_materials)
        binding["photographic_materials"] = banks["surfaces"].index_sha
        binding["sources"]["photographic_material_training.py"] = sha(
            source / "photographic_material_training.py"
        )
    if a.camera_sources:
        from unified_camera_sampling import camera_sources

        active, sampling = camera_sources(a.camera_sources, a.tile)
        binding["camera_sampling"] = sampling
        binding["calibration_banks"] = {k: banks[k].index_sha for k in ("paired", "native")}
        banks.update(active)
        for k in active:
            binding[k] = active[k].index_sha
        binding["sources"]["unified_camera_sampling.py"] = sha(
            source / "unified_camera_sampling.py"
        )
        for name in (
            "paired_training.py",
            "raw_clean.py",
            "paired_admission.py",
            "raw_admission.py",
            "personal_admission.py",
            "data.py",
        ):
            binding["sources"][name] = sha(model_source / name)
    if a.read_likelihood:
        binding["sources"]["read_likelihood.py"] = sha(model_source / "read_likelihood.py")
    if a.optical_conditioning or a.native_psf_strength is not None:
        binding["sources"]["optical_conditioning.py"] = sha(
            model_source / "optical_conditioning.py"
        )
    if a.coherent_coordinates:
        for filename in ("spectral_coordinates.py", "spectral_ca.py"):
            binding["sources"][filename] = sha(model_source / filename)
    if a.material_context is not None:
        binding["material_context"] = a.material_context
    if a.ordinary_batches:
        binding["ordinary_batches"] = True
    if a.balance_tasks:
        from paired_gradient_training import balance_accumulation

        binding["balanced_gradients"] = "previous-adam-metric"
        binding["sources"]["paired_gradient_training.py"] = sha(
            source / "paired_gradient_training.py"
        )
        training_only = set(head.parameters())
    if a.optics_lr_ratio != 1:
        binding["optics_lr_ratio"] = a.optics_lr_ratio
    if a.paired_optics:
        binding["paired_optics"] = True
        if a.shared_psf:
            binding["shared_psf"] = (
                "identical detector codes, distinct calibrated PSFs and integrated targets"
            )
            if a.optical_profiles:
                binding["optical_profiles"] = "target-relative backtracking and PSF-null loss"
            if a.circular_pupil:
                binding["circular_pupil"] = "2:1 circular aperture and FWHM-matched Gaussian"
                binding["sources"]["diffraction_training.py"] = sha(source / "diffraction_training.py")
        if a.shaded_optics:
            binding["shaded_optics"] = True
        for name in (
            "paired_optical_training.py",
            "coupled_sensor_training.py",
            "unified_training_optics.py",
        ):
            binding["sources"][name] = sha(source / name)
        binding["sources"]["ca_optics.py"] = sha(model_source / "ca_optics.py")
    if a.calibrated_teacher_psf:
        binding["teacher_psf"] = "per-example simulated excess width in native pixels"
        binding["sources"]["spectral_ca.py"] = sha(model_source / "spectral_ca.py")
    if a.native_psf_strength is not None:
        binding["sources"]["optical_conditioning_cuda.py"] = sha(model_source / "optical_conditioning_cuda.py")
    if a.frame_optical_teacher:
        binding["frame_optical_teacher"] = sha(parent)
        for name in ("calibrated_frame_teacher.py", "projected_distillation.py"):
            binding["sources"][name] = sha(source / name)
    if a.orientation_distillation:
        binding["orientation_distillation"] = (
            "four alternating registered Bayer views; one inference pass"
        )
        binding["sources"]["orientation_distillation.py"] = sha(
            source / "orientation_distillation.py"
        )
        binding["sources"]["self_ensemble.py"] = sha(model_source / "self_ensemble.py")
    if a.projected_distillation:
        binding["projected_distillation"] = "8px masked mean-color and detail GAT projections"
        binding["sources"]["projected_distillation.py"] = sha(source / "projected_distillation.py")
    if a.independent_teacher:
        binding["independent_teacher"] = "fresh photons and electronics, shared lens, gain and ADC"
        binding["sources"]["independent_teacher_training.py"] = sha(source / "independent_teacher_training.py")
    if a.physical_radiance_risk:
        binding["physical_radiance_risk"] = "proper signed radiance score, observed within-phase variance"
        binding["sources"]["physical_radiance_training.py"] = sha(source / "physical_radiance_training.py")
    if a.decoder_hint:
        binding["decoder_hint"] = "half-resolution detail and shared-PSF response, spatially cross-fitted"
        binding["sources"]["decoder_hint_training.py"] = sha(source / "decoder_hint_training.py")
    if a.teacher_risk:
        binding["teacher_risk"] = True
        if a.block_color_risk:
            binding["block_color_risk"] = "32-pixel reference-site color projection"
        if a.noise_floor_risk:
            binding["teacher_noise_floor"] = "variance of local constant CFA patch"
        binding["sources"]["training_photo_risk.py"] = sha(source / "training_photo_risk.py")
    if a.color_interventions:
        binding["color_interventions"] = True
    if a.independent_occlusions:
        binding["independent_occlusions"] = True
        binding["sources"]["train_unified_materials.py"] = sha(
            source / "train_unified_materials.py"
        )
    if a.repeat_photo_risk:
        binding["repeat_photo_risk"] = True
        if a.paired_read:
            binding["paired_read"] = "fixed photoelectrons and two independent electronic readouts"
        if a.repeat_variance:
            binding["repeat_variance"] = "matched teacher, native and area-4 radiance"
        binding["sources"]["training_photo_risk.py"] = sha(source / "training_photo_risk.py")
    if a.registered_adc:
        binding["sources"]["noiseless_optics.py"] = sha(model_source / "noiseless_optics.py")
    if a.warm_camera:
        binding["backbone_parent"] = DONOR
        binding["sources"]["unified_camera_stem.py"] = sha(model_source / "unified_camera_stem.py")
        binding["sources"]["pretrained_rgb.py"] = sha(model_source / "pretrained_rgb.py")
    if a.detector_prox:
        binding["sources"]["detector_prox.py"] = sha(model_source / "detector_prox.py")
    if a.warm_frame:
        binding["backbone_parent"] = sha(parent)
        binding["sources"]["unified_native_frame.py"] = sha(
            model_source / "unified_native_frame.py"
        )
        binding["sources"]["pretrained_rgb.py"] = sha(model_source / "pretrained_rgb.py")
    if a.coupled_factorial:
        binding["coupled_factorial"] = True
        binding["sources"]["coupled_sensor_training.py"] = sha(
            source / "coupled_sensor_training.py"
        )
    if a.spectral_step_ratio != 1:
        binding["spectral_step_ratio"] = a.spectral_step_ratio
        binding["sources"]["spectral_stem_training.py"] = sha(source / "spectral_stem_training.py")
    if a.noise_anchor:
        binding["anchor"] = "variance-conditioned-malvar"
        binding["sources"]["noise_anchor.py"] = sha(model_source / "noise_anchor.py")
    if a.pixelshift:
        binding["pixelshift"] = banks["pixelshift"].index_sha
        binding["sources"]["pixelshift_training.py"] = sha(source / "pixelshift_training.py")
    if a.registered_blind:
        binding["registered_blind"] = True
    if a.branch_state:
        if sha(a.branch_state) != a.branch_sha256:
            raise ValueError("Forked state digest differs")
        binding["branch_state"] = a.branch_sha256
    if a.optical_output:
        binding["sources"]["optical_output.py"] = sha(model_source / "optical_output.py")
        binding["sources"]["optical_conditioning.py"] = sha(model_source / "optical_conditioning.py")
        if a.optical_output_init:
            binding["optical_output_init"] = sha(a.optical_output_init)
    if a.psf_channel_init:
        if sha(a.psf_channel_init) != a.psf_channel_sha256:
            raise ValueError("PSF initialization checksum mismatch")
        binding["psf_channel_init"] = a.psf_channel_sha256
        binding["sources"]["psf_initialization.py"] = sha(source / "psf_initialization.py")
    i0, elapsed, counts = 0, 0.0, {}
    continuing = (out / "state.pt").exists()
    if continuing or a.branch_state:
        state = torch.load(
            out / "state.pt" if continuing else a.branch_state,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        for key in (
            "architecture",
            "batch",
            "steps",
            "paired",
            "native",
            "photo",
            "teacher",
            "geometry",
        ):
            inherited = state["binding"][key]
            if (
                a.camera_sources
                and not continuing
                and key in ("paired", "native")
                and "camera_sampling" not in state["binding"]
            ):
                if inherited == binding["calibration_banks"][key]:
                    continue
            if binding[key] != inherited:
                raise ValueError(f"Branch would change the bound {key}")
        if continuing and state["binding"] != binding:
            raise ValueError("Training source, input, or schedule changed on resume")
        add_prox = a.detector_prox and state["binding"].get("detector") != "learned-prox"
        add_spectrum = a.coherent_coordinates and "spectral_coordinates" not in state["binding"]
        add_encoder = a.optical_conditioning and "optical_conditioning" not in state["binding"]
        add_output = a.optical_output and "optical_output" not in state["binding"]
        if a.optical_output_init and not (continuing or add_output):
            raise ValueError("The parent already has a trained PSF output kernel")
        if (add_encoder or add_output) and sum(map(bool, (add_encoder, add_output, add_prox, add_spectrum))) > 1:
            raise ValueError("Add one optical module per matched optimizer fork")
        new_module = (
            "backbone.optical_output"
            if add_output
            else "backbone.optical_conditioning"
            if add_encoder
            else "detector_prox"
            if add_prox
            else "spectral_coordinates"
            if add_spectrum
            else None
        )
        for model, weights in ((net, "model"), (ema, "ema")):
            inherited = state[weights]
            if new_module:
                extra = {
                    new_module + "." + k: v
                    for k, v in model.get_submodule(new_module).state_dict().items()
                }
                inherited = {**inherited, **extra}
            model.load_state_dict(inherited)
        if new_module and not ((add_encoder or add_output) and len(state["opt"]["param_groups"]) == 2):
            indices = state["opt"]["param_groups"][0]["params"]
            old_count = len(params) - len(list(net.get_submodule(new_module).parameters()))
            if indices != list(range(old_count)):
                raise ValueError("Unexpected parent optimizer parameter ordering")
            indices.extend(range(old_count, len(params)))
        head.load_state_dict(state["head"])
        if len(state["opt"]["param_groups"]) > 1:
            if a.optics_lr_ratio == 1 or (new_module and not (add_encoder or add_output)):
                raise ValueError(
                    "Keep the optical parameter group when forking its optimizer state"
                )
            optical_parameter_group(opt, net, a.optics_lr_ratio)
            if add_encoder or add_output:
                # torch assigns serialized parameter IDs in *group order*. The
                # new encoder parameters are appended after all old physical slots.
                groups = state["opt"]["param_groups"]
                start = sum(len(g["params"]) for g in groups)
                if [p for g in groups for p in g["params"]] != list(range(start)):
                    raise ValueError("Unexpected parent optimizer parameter identifiers")
                groups[1]["params"].extend(range(start, len(params)))
        opt.load_state_dict(state["opt"])
        if a.psf_channel_init and not continuing:
            from psf_initialization import initialize_psf_channels

            initialize_psf_channels(net, ema, opt, a.psf_channel_init, a.branch_sha256)
        i0, elapsed, counts = state["step"], state["seconds"], state["counts"]
        if not continuing and (a.warm_frame or a.warm_camera):
            from spectral_stem_training import change_coordinates

            old_scale = state["binding"].get("spectral_step_ratio", 1.0)
            change_coordinates(net, ema, opt, a.spectral_step_ratio / old_scale)
        del state
    if a.initial_decoder and not continuing and a.spectral_step_ratio != 1:
        from spectral_stem_training import change_coordinates

        change_coordinates(net, ema, opt, a.spectral_step_ratio)
    if a.optics_lr_ratio != 1 and len(opt.param_groups) == 1:
        optical_parameter_group(opt, net, a.optics_lr_ratio)
    if a.spectral_step_ratio != 1:
        from spectral_stem_training import condition_spectral_inputs

        condition_spectral_inputs(net.stem, a.spectral_step_ratio)
    total = a.benchmark or a.until or a.steps
    if total <= i0:
        raise ValueError("Requested updates already completed")
    print(
        json.dumps(
            dict(
                start=i0,
                total=total,
                parameters=sum(v.numel() for v in net.parameters()),
                device=torch.cuda.get_device_name(),
                binding=binding,
            )
        ),
        flush=True,
    )
    tick = time.monotonic()
    for i in range(i0, total):
        # A matched fork replaces one native-camera slot and one ordinary-photo
        # slot per forty updates. Other domains retain their original seeds.
        multishot = a.pixelshift is not None and i % 40 in (7, 33)
        lr = (
            a.peak_lr
            * min(1, (i + 1) / 300)
            * (0.01 + 0.99 * (1 + math.cos(math.pi * i / a.steps)) / 2)
        )
        opt.param_groups[0]["lr"] = lr
        if a.optics_lr_ratio != 1:
            opt.param_groups[1]["lr"] = lr * a.optics_lr_ratio
        opt.zero_grad(set_to_none=True)
        accumulation = a.batch // a.microbatch
        for j in range(accumulation):
            seed = 2431307 + i * a.batch + j * a.microbatch
            torch.manual_seed(seed)
            gen = torch.Generator(device="cuda").manual_seed(seed)
            rng = np.random.default_rng(seed)
            repeated = False
            slot = training_slot(i, j, a.ordinary_batches)
            is_pixelshift = multishot and slot == i
            if is_pixelshift:
                b = banks["pixelshift"].observation(a.microbatch, a.tile, gen, rng)
            else:
                crossed = (a.crossed_cfa and SCHEDULE[slot % len(SCHEDULE)] in ("photo", "optical")
                           and (slot // len(SCHEDULE)) % 3 == 1)
                repeated = (
                    a.repeat_photo_risk
                    and not crossed
                    and SCHEDULE[slot % len(SCHEDULE)] == "photo"
                    and (
                        (slot // len(SCHEDULE)) % 2 == 0
                        or a.paired_read
                        and (slot // len(SCHEDULE)) % 8 == 1
                    )
                )
                differential = a.differential_photos and repeated and (slot // len(SCHEDULE)) % 4 == 0
                size = a.tile
                if a.material_context is not None and slot % len(SCHEDULE) == SCHEDULE.index(
                    "factorial"
                ):
                    size = a.material_context
                b = draw(
                    banks,
                    slot,
                    a.microbatch // (4 if differential else 2) if repeated else a.microbatch,
                    size,
                    gen,
                    rng,
                    separate_colors=a.color_interventions,
                    paired_optics=a.paired_optics,
                    independent_occlusions=a.independent_occlusions,
                    shaded_optics=a.shaded_optics,
                    shared_psf=a.shared_psf,
                    circular_pupil=a.circular_pupil,
                    crossed_cfa=crossed,
                    continuous_noise=a.continuous_noise,
                    wide_read=a.wide_read,
                    phase_exposures=a.phase_exposures,
                    woven_materials=a.woven_materials,
                )
                if a.shaded_optics and b.get("optical_pair"):
                    b["optical_envelope"] = True
                if a.optical_profiles and b.get("shared_psf"):
                    b["optical_profiles"] = True
                if a.material_shape and b["domain"] == "factorial":
                    b["material_shape"] = True
                if a.material_partition and b["domain"] == "factorial":
                    b["material_partition"] = True
                if differential:
                    from differential_photo_training import differential_exposures

                    b = differential_exposures(b, gen)
                elif repeated:
                    from training_photo_risk import repeat_photo

                    b = repeat_photo(
                        b,
                        gen,
                        bracket=a.exposure_brackets and (slot // len(SCHEDULE)) % 4 == 2,
                        paired_read=a.paired_read and (slot // len(SCHEDULE)) % 8 in (0, 1),
                    )
            loss = step_loss(
                net,
                head,
                mentors,
                context,
                b,
                i,
                a.steps,
                gen,
                registered_blind=a.registered_blind,
                coupled_factorial=a.coupled_factorial,
                sensor_tails=sensor_tails,
                repeat_photos=repeated,
                color_interventions=a.color_interventions,
                teacher_risk=a.teacher_risk,
                projected_distillation=a.projected_distillation,
                orientation_distillation=a.orientation_distillation,
                noise_floor_risk=a.noise_floor_risk,
                block_color_risk=a.block_color_risk,
                repeat_variance=a.repeat_variance,
                calibrated_teacher_psf=a.calibrated_teacher_psf,
                physical_radiance_risk=a.physical_radiance_risk,
                independent_teacher=a.independent_teacher,
                quality_fade=a.quality_fade,
                domain_step=slot,
            )
            if a.balance_tasks:
                loss.backward()
                if j == 0:
                    first = {p: p.grad for p in params}
                    opt.zero_grad(set_to_none=True)
                else:
                    task_norms, task_weight = balance_accumulation(opt, first, training_only)
                    del first
            else:
                (loss / accumulation).backward()
            cycle = "pixelshift" if is_pixelshift else SCHEDULE[slot % len(SCHEDULE)]
            if b.get("crossed_cfa"):
                cycle = "crossed_cfa_" + cycle
            counts[cycle] = counts.get(cycle, 0) + a.microbatch
        if a.spectral_step_ratio != 1:
            net.stem.weight.grad[:, 21:].div_(a.spectral_step_ratio)
        gnorm = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm, error_if_nonfinite=True)
        if a.spectral_step_ratio != 1:
            net.stem.weight.grad[:, 21:].mul_(a.spectral_step_ratio)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()),
                [v.detach() for v in net.parameters()],
                max(0.001, 1 / min(1000, i + 1)),
            )
        step = i + 1
        cycle = "pixelshift" if multishot else SCHEDULE[i % len(SCHEDULE)]
        if step <= 20 or step % 50 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        domain=cycle,
                        loss=float(loss.detach()),
                        grad=float(gnorm),
                        lr=lr,
                        clipping_multiplier=min(1.0, a.max_grad_norm / max(float(gnorm), 1e-12)),
                        seconds=elapsed + time.monotonic() - tick,
                        **(
                            {
                                "task_norms": task_norms.tolist(),
                                "first_task_weight": float(task_weight),
                            }
                            if a.balance_tasks
                            else {}
                        ),
                    )
                ),
                flush=True,
            )
        if a.benchmark and step == total:
            torch.cuda.synchronize()
            (out / "benchmark.json").write_text(
                json.dumps(
                    dict(
                        updates=step - i0,
                        seconds=time.monotonic() - tick,
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                        batch=a.batch,
                        microbatch=a.microbatch,
                        device=torch.cuda.get_device_name(),
                        binding=binding,
                    ),
                    indent=2,
                )
                + "\n"
            )
            return
        if not a.benchmark and (step % 500 == 0 or step == total):
            seconds = elapsed + time.monotonic() - tick
            rec = dict(step=step, seconds=seconds, counts=counts, binding=binding)
            atomic(
                out / "state.pt",
                lambda path, rec=rec: torch.save(
                    dict(
                        **rec,
                        model=net.state_dict(),
                        ema=ema.state_dict(),
                        head=head.state_dict(),
                        opt=opt.state_dict(),
                    ),
                    path,
                ),
            )
            if step % a.snapshot_every == 0 or step in (500, 1000) or step == total:
                from spectral_stem_training import export_weights

                weight = out / f"ema-{step:06d}.safetensors"
                atomic(
                    weight,
                    lambda path, step=step: save_file(
                        export_weights(ema, a.spectral_step_ratio),
                        str(path),
                        metadata=dict(
                            architecture=architecture,
                            weights="EMA",
                            **radiometry,
                            step=str(step),
                            donor=DONOR,
                            anchor=binding.get("anchor", "malvar"),
                            detector=binding["detector"],
                            color_gate=a.color_gate,
                        ),
                    ),
                )
                rec["checkpoint_sha256"] = sha(weight)
                atomic(
                    out / "training.json",
                    lambda p, rec=rec: p.write_text(json.dumps(rec, indent=2) + "\n"),
                )


if __name__ == "__main__":
    main()
