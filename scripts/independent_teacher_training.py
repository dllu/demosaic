"""Distill from a separate Bayer exposure with the student's optical and ADC calibration."""

import torch
from coupled_sensor_training import coupled_observation

from demosaic.cfa import mosaic


@torch.no_grad()
def independent_observation(batch, span, generator, sensor_tails=None):
    """Redraw photons and read noise, preserving calibrated codes and shared optical states."""
    if batch.get("mask") is not None or span is None:
        return batch
    if batch.get("optical_pair"):
        mean = batch["detector_expectation"]
        states = 2
    elif batch["domain"] in ("photo", "native"):
        mean = mosaic(batch["target"], batch["colors"])
        states = 1
    else:
        return batch
    # Keep the student's observations, augmentation and optimization RNG streams identical.
    new_rng = torch.Generator(device=mean.device).manual_seed(generator.initial_seed() ^ 0x3D7285)
    sample = coupled_observation(mean, batch["shot"], batch["read"], new_rng, states=states)
    sampled = dict(batch, raw=sample.clamp(-0.025 if batch["domain"] == "photo" else -0.03, 1))
    if sensor_tails is not None and not batch.get("differential_photo"):
        sensor_tails.apply(sampled, new_rng)
    maximum_code = (batch["saturation_cutoff"] * span + 0.5).round()
    sampled["raw"] = torch.minimum((sampled["raw"] * span).round(), maximum_code) / span
    return sampled
