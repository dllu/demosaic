"""Project a teacher's proposed GAT correction onto independently measured target evidence."""

import torch
from torch.nn import functional as F

from demosaic.unified_gat import signed_gat


def projected_teacher_loss(student, teacher, batch, width=8):
    """Use independently fitted amplitudes for each block's mean color and native detail.

    Student and teacher are in signed GAT coordinates. Only observed target sites
    contribute to the fit, including for paired shots with a sparse CFA reference.
    """
    interior = (..., slice(8, -8), slice(8, -8))
    pred = student[interior].float()
    with torch.no_grad():
        target = batch["target"][interior]
        mask = batch.get("mask")
        valid = (
            torch.ones_like(pred, dtype=torch.bool)
            if mask is None
            else mask[interior].bool().expand_as(pred)
        )
        target = signed_gat(torch.where(valid, target, 0), batch["shot"], batch["read"])
        h, w = pred.shape[-2:]
        padding = (0, -w % width, 0, -h % width)

        def blocks(x):
            padded = F.pad(x, padding)
            return padded.unfold(2, width, width).unfold(3, width, width)

        observed = blocks(valid)
        count = observed.sum((-2, -1), keepdim=True).clamp_min(1)
        proposal = blocks(torch.where(valid, teacher[interior] - pred, 0))
        error = blocks(torch.where(valid, target - pred, 0))
        proposal_mean = proposal.sum((-2, -1), keepdim=True) / count
        error_mean = error.sum((-2, -1), keepdim=True) / count
        scale = 0.004 + 0.24 * batch["shot"].reshape(-1).sqrt()
        ridge = (
            observed.sum((1, 4, 5), keepdim=True) * (0.1 * scale.view(-1, 1, 1, 1, 1, 1)).square()
        )

        def projection(direction, reference):
            covariance = (direction * reference).sum((1, 4, 5), keepdim=True)
            power = direction.square().sum((1, 4, 5), keepdim=True)
            return direction * (covariance / (power + ridge).clamp_min(1e-20)).clamp(0, 1)

        coarse = observed * proposal_mean
        reference_mean = observed * error_mean
        adjustment = projection(coarse, reference_mean) + projection(
            proposal - coarse, error - reference_mean
        )
        # Undo the non-overlapping unfold, including any partial boundary block.
        adjustment = adjustment.permute(0, 1, 2, 4, 3, 5).reshape(
            len(pred), pred.shape[1], h + padding[3], w + padding[1]
        )
        fitted = pred + adjustment[..., :h, :w]

    residual = torch.where(valid, pred - fitted, 0)
    mse = residual.square().sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp_min(1)
    return torch.log1p(mse / scale.square()).mean()
