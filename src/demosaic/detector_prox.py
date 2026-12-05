"""One spatially learned update from the censored forward-model innovation."""

import torch
from torch import nn
from torch.nn import functional as F

from .unified_gat import signed_gat


class DetectorProx(nn.Module):
    """Predict a signed-GAT correction on the packed grid with no noisy residual bypass."""

    def __init__(self):
        super().__init__()
        # At four native positions: RGB estimate, plus residual, clipping and log noise
        # per measured phase. CFA identifiers preserve the acquisition pattern.
        self.patch = nn.Conv2d(47, 24, 1)
        self.context = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=2, dilation=2, groups=24), nn.SiLU(), nn.Conv2d(24, 24, 1)
        )
        self.innovation = nn.Conv2d(4, 24, 5, padding=2, bias=False)
        self.update = nn.Conv2d(24, 12, 1, bias=False)
        nn.init.zeros_(self.update.weight)

    def forward(
        self, proposal, residual, mu, saturated, colors, span, shot, read, context, flow, blur
    ):
        # The predicted mean sets the variance. Using the observed value here would
        # correlate the whitening factor with the sign of the innovation.
        sigma = (shot * mu.detach().clamp_min(0) + read + (1 / 65535) ** 2 / 12).sqrt()
        z = signed_gat(proposal, shot, read)
        phase_id = (colors.float() - 1)[:, :, None, None].expand_as(mu)
        innovation = torch.asinh(residual / sigma)
        features = torch.cat(
            (
                F.pixel_unshuffle(z / span, 2),
                innovation,
                saturated.float(),
                torch.log2(sigma).clamp_min(-20) / 10,
                phase_id,
                F.pixel_unshuffle(context, 2),
                F.avg_pool2d(flow, 2) / 4,
                blur.reshape(-1, 3, 1, 1).expand(-1, -1, *mu.shape[-2:]) / 2,
            ),
            1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.training and z.is_cuda):
            local = F.silu(self.patch(features))
            gates = 1 + self.context(local).tanh()
            delta = self.update(gates * self.innovation(innovation))
        return z + span * F.pixel_shuffle(delta.float(), 2)
