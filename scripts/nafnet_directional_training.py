"""Pair PSF states on a common ADC draw, with independently perturbed lens metadata."""

import numpy as np
import torch
from paired_optical_training import optical_pair
from torch.nn import functional as F
from unified_frame_training import calibrate_adc
from unified_training_data import PROFILES

from demosaic.ca_optics import optical_blur
from demosaic.sensor_optics import DetectorGrid
from demosaic.unified_gat import signed_gat


def optical_batch(src, step, offset, count, size, effective):
    first = ((step - 1) * effective + offset) // 2
    image = src.photos(first, count // 2, 2 * size, None, redraw_small=True)
    seed = src.sampler.seed + 8192 * step + offset
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=image.device).manual_seed(seed)
    profile = PROFILES[int(rng.integers(len(PROFILES)))]
    pupil = ("field", "circular", "circular", None)[int(rng.integers(4))]
    b = optical_pair(
        image,
        size,
        g,
        *profile,
        shaded=rng.random() < 0.35,
        shared_psf=True,
        pupil_model=pupil,
        decentered=True,
    )
    src.tails.apply(b, g, negative_only=True)
    calibrate_adc(b, g, states=2)
    b["domain"] = pupil or "gaussian"
    return b


def optical_risk(z, b, *, stages=None, edge_weight=0.04):
    """Reproject linear errors at the true color positions and bound edge overshoot."""
    pred = signed_gat(z, b["shot"], b["read"], inverse=True)
    target = b["target"]
    # Native-grid Gaussian approximation for the MTF of the sharp state. Project
    # differences to cancel discretization bias versus the 2x pupil simulator.
    err = optical_blur(pred - target, b["sigma"] / 2)
    residual = DetectorGrid(b["raw"], b["colors"], b["truth_field"]).project(err)
    var = (
        b["shot"][:, None, None, None] * b["detector_expectation"] + b["read"][:, None, None, None]
    )
    valid = (b["raw"] < b["saturation_cutoff"]).float()
    projection = torch.log1p(residual.square() / (var + 0.003**2)) * valid
    high = F.max_pool2d(target, 7, 1, 3)
    low = -F.max_pool2d(-target, 7, 1, 3)
    span = high - low
    noise = (
        b["shot"][:, None, None, None] * target.clamp_min(0) + b["read"][:, None, None, None]
    ).sqrt()
    excess = (pred - high).relu() + (low - pred).relu()
    edge = span.square() / (span.square() + 9 * noise.square() + 0.002**2)
    if stages is None:
        risk = edge * torch.log1p((excess / (0.009 * span + 0.2 * noise + 0.0002)).square())
    else:
        # Use the optical target's range, independent of the learned base.
        # A finite noise floor limits gradients on low-contrast edges.
        def penalty(amount):
            scaled = (amount - 0.004 * span).relu() / (0.009 * span + 0.2 * noise + 0.0002)
            return F.smooth_l1_loss(scaled, torch.zeros_like(scaled), reduction="none")

        risk = 0.5 * penalty(excess)
        for key in ("optical", "proposal"):
            linear = signed_gat(stages[key], b["shot"], b["read"], inverse=True)
            risk = risk + 0.25 * penalty((linear - high).relu() + (low - linear).relu())
        risk = edge * risk
    return (
        0.045 * projection[..., 5:-5, 5:-5].mean() + edge_weight * risk[..., 10:-10, 10:-10].mean()
    )


@torch.no_grad()
def rank_blocks(model, batches):
    """Retain the blocks making the largest relative changes in each scale on training crops."""
    from train_nafnet_continuation import predict

    from demosaic.directional_nafnet import block_groups

    groups = block_groups(model)
    scores = {module: [] for group in groups for module in group}

    def measure(layer, inputs, output):
        before = inputs[0].float()
        scores[layer].append(
            (output.float() - before).square().mean() / (before.square().mean() + 1e-10)
        )

    hooks = [layer.register_forward_hook(measure) for layer in scores]
    try:
        for b in batches:
            predict(model, b, False)
    finally:
        for hook in hooks:
            hook.remove()
    result = []
    for group in groups:
        energy = torch.stack([torch.stack(scores[layer]).mean() for layer in group])
        if not torch.isfinite(energy).all():
            raise ValueError("Non-finite training calibration")
        result.append(sorted(energy.topk(len(group) // 2).indices.tolist()))
    return result
