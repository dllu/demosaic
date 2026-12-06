"""Average registered training-teacher views on the native Bayer grid."""

import torch
from unified_wide_training import teach

from demosaic.cfa import pack, unpack
from demosaic.self_ensemble import _transform


def transform_field(field, turns, reflected):
    """Rotate each red/blue displacement vector and its sampling position together."""
    xy = _transform(field, turns, reflected).unflatten(1, (2, 2))
    dx, dy = xy.unbind(2)
    u, v = ((dx, dy), (dy, -dx), (-dx, -dy), (-dy, dx))[turns]
    return torch.stack((-u if reflected else u, v), dim=2).flatten(1, 2)


@torch.no_grad()
def orientation_teacher(teacher, batch, *, optical, calibrated_psf, seed):
    # Each quartet contains opposing directions in both reflected and unreflected
    # coordinates. Alternating the coset samples all eight exact CFA symmetries.
    parity = seed % 2
    raw = unpack(batch["raw"])
    colors = batch["colors"].reshape(-1, 1, 2, 2)
    total = None
    for reflected in (False, True):
        for turns in ((parity + int(reflected)) % 2, (parity + int(reflected)) % 2 + 2):
            rotated = dict(batch)
            rotated["raw"] = pack(_transform(raw, turns, reflected))
            rotated["colors"] = _transform(colors, turns, reflected).flatten(1)
            if optical:
                rotated["truth_field"] = transform_field(batch["truth_field"], turns, reflected)
            estimate = teach(teacher, rotated, optical=optical, calibrated_psf=calibrated_psf)
            if reflected:
                estimate = estimate.flip(-1)
            estimate = torch.rot90(estimate, -turns, (-2, -1))
            total = estimate if total is None else total + estimate
    return total * 0.25
