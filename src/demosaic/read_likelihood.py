"""A one-sided read-noise mixture for physically implausible sub-black Bayer codes."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class ReadLikelihood:
    prior: float
    scale: float

    def __post_init__(self):
        if not 0 < self.prior < 1 or not 1 < self.scale < math.inf:
            raise ValueError("Expected a finite read-outlier scale > 1 and a prior in (0,1)")

    def marginalize(self, packed, read):
        """Estimate each input from its code and four neighboring samples of the same phase."""
        raw = packed if packed.dtype == torch.float64 else packed.float()
        read = torch.as_tensor(read, device=raw.device, dtype=raw.dtype).reshape(-1, 1, 1, 1)
        z = raw.clamp_max(0) / read.clamp_min(1e-16).sqrt()
        # For a negative observation, the ordinary Gaussian likelihood attains its
        # maximum at zero photons. Use this conservative evidence for contamination.
        log_prior = math.log(self.prior / ((1 - self.prior) * self.scale))
        log_odds = log_prior + 0.5 * z.square() * (1 - self.scale**-2)
        weight = log_odds.sigmoid() * ((read > 0) & (raw < 0))
        padded = F.pad(
            raw, (1, 1, 1, 1), mode="reflect" if min(raw.shape[-2:]) > 1 else "replicate"
        )
        left, right = padded[..., 1:-1, :-2], padded[..., 1:-1, 2:]
        top, bottom = padded[..., :-2, 1:-1], padded[..., 2:, 1:-1]
        middle_sum = torch.maximum(left.minimum(right), top.minimum(bottom)) + torch.minimum(
            left.maximum(right), top.maximum(bottom)
        )
        return torch.lerp(raw, 0.5 * middle_sum, weight)
