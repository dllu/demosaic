"""Project the quantization-only part of a camera batch through its calibrated optics."""

import torch

from .bayer_geometry import rectified_phases
from .cfa import malvar
from .sensor_optics import DetectorGrid
from .unified_naf import detector_blur


def noiseless_projection(prediction, raw, colors, wb, flow, blur, cutoff, shot, read):
    """Lift a measured detector innovation into RGB only where shot and read noise are zero."""
    batch = len(raw)
    exact = ((shot == 0) & (read == 0)).reshape(batch)
    indices = exact.nonzero().flatten()
    if not len(indices):
        return prediction
    # For these exposures the signed GAT and its inverse are both the identity.
    with torch.autocast(raw.device.type, enabled=False):
        proposal, observation, phases, offsets, sigma, white_balance = (
            tensor.index_select(0, indices) for tensor in (prediction, raw, colors, flow, blur, wb)
        )
        limit = torch.broadcast_to(cutoff, raw.shape).index_select(0, indices)
        grid = DetectorGrid(observation, phases, offsets)
        expected = grid.project(detector_blur(proposal, sigma.mean((-1, -2))))
        residual = torch.where(
            observation >= limit, (limit - expected).clamp_min(0), observation - expected
        )
        residual = torch.where(observation > 1 / 65535, residual, 0)
        aligned = rectified_phases(residual, phases, offsets)
        estimate = proposal + malvar(aligned, phases, white_balance)
        return prediction.index_copy(0, indices, estimate)
