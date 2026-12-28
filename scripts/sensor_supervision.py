"""Supervise the noise-free detector on simulated data without exporting another head."""

from torch import nn

from demosaic.cfa import mosaic, pack
from demosaic.unified_gat import signed_gat


def attach_mosaic_head(model):
    # A training-only residual at each original Bayer site, before rectification.
    head = nn.Conv2d(64, 1, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    model.training_mosaic = head


def detector_target(batch):
    if batch["mask"] is not None:
        return None
    if batch.get("optical_pair"):
        return batch["detector_expectation"]
    if batch["domain"] not in ("photo", "native", "flat", "repeat", "strand"):
        return None
    if "detector_expectation" in batch:
        return batch["detector_expectation"]
    return mosaic(batch["target"], batch["colors"]).clamp_min(0)


def with_mosaic_loss(model, batch, weight, forward):
    if not weight:
        return forward()
    target = detector_target(batch)
    if target is None:
        return forward()
    hidden = []
    with model.backbone.ending.register_forward_pre_hook(
        lambda layer, inputs: hidden.append(inputs[0])
    ):
        value = forward()
    if len(hidden) != 1:
        raise ValueError("Training patches require a single trunk pass")
    raw = batch["raw"]
    correction = model.training_mosaic(hidden.pop().float())
    residual = pack(correction[..., : 2 * raw.shape[-2], : 2 * raw.shape[-1]])
    shot, read = batch["shot"], batch["read"]
    delta = signed_gat(raw, shot, read) - signed_gat(target, shot, read)
    valid = (raw < batch["saturation_cutoff"]) & (target < batch["saturation_cutoff"])
    scale = 0.006 + 0.5 * shot.sqrt()[:, None, None, None]
    error = ((delta + residual) / scale)[..., 4:-4, 4:-4]
    mask = valid[..., 4:-4, 4:-4]
    dims = (1, 2, 3)
    cost = (error.square() * mask).sum(dims) / mask.sum(dims).clamp_min(1)
    return value + weight * cost.log1p().mean()
