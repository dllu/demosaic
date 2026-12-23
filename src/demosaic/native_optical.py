"""A metadata-conditioned local optical correction for the trained native NAFNet."""

import torch
from torch import nn
from torch.nn import functional as F

from .unified_backbone import NativeSensorBackbone
from .unified_gat import signed_gat


class OpticalNAFNet(NativeSensorBackbone):
    """Keep the blind trunk and learn a bounded combination of local image derivatives."""

    def __init__(self, family="nafnet"):
        if family != "nafnet":
            raise ValueError("The optical readout requires NAFNet")
        super().__init__(family)
        # RGB, two local RGB detail bands, three PSF widths, four signed CA offsets,
        # and two noise parameters. A zero-initialized last layer starts at the parent.
        self.optical_head = nn.Sequential(
            nn.Conv2d(18, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(32, 12, 1),
        )
        nn.init.zeros_(self.optical_head[-1].weight)
        nn.init.zeros_(self.optical_head[-1].bias)

    def forward(
        self,
        packed,
        variance,
        colors,
        wb=None,
        matrix=None,
        *,
        lens_offsets=None,
        prior_present=None,
        blur_sigma=None,
        saturation_cutoff=None,
        return_gat=False,
        return_base=False,
    ):
        z = super().forward(
            packed,
            variance,
            colors,
            wb,
            matrix,
            lens_offsets=lens_offsets,
            prior_present=prior_present,
            blur_sigma=blur_sigma,
            saturation_cutoff=saturation_cutoff,
            return_gat=True,
        )
        base = z
        sigma = self.optical_sigma if blur_sigma is None else blur_sigma
        if sigma is not None or lens_offsets is not None:
            b, _, h, w = z.shape
            widths = (
                z.new_zeros(1, 3, 1, 1)
                if sigma is None
                else torch.as_tensor(sigma, device=z.device, dtype=z.dtype)
                .reshape(-1, 3, 1, 1)
                .clamp(0, 3)
            )
            offsets = z.new_zeros(1, 4, 1, 1) if lens_offsets is None else lens_offsets
            if prior_present is not None:
                offsets = offsets * torch.as_tensor(prior_present, device=z.device).reshape(
                    -1, 1, 1, 1
                )
            offsets = offsets.expand(b, 4, h, w).clamp(-4, 4)
            widths = widths.expand(b, 3, h, w)
            shot, read = (
                torch.as_tensor(v, device=z.device).reshape(-1, 1, 1, 1)
                for v in (self.shot, self.read)
            )
            noise = torch.cat([v.clamp_min(0).sqrt().expand(b, 1, h, w) for v in (shot, read)], 1)
            # Differences vanish on a constant patch, including at image boundaries.
            halo = F.pad(z, (1, 1, 1, 1), mode="replicate")
            dx = (halo[..., 1:-1, 2:] - halo[..., 1:-1, :-2]) * 0.5
            dy = (halo[..., 2:, 1:-1] - halo[..., :-2, 1:-1]) * 0.5
            fine = z - F.avg_pool2d(halo, 3, 1)
            broad = z - F.avg_pool2d(F.pad(z, (3, 3, 3, 3), mode="replicate"), 7, 1)
            features = torch.cat((z, fine, broad, widths, offsets, noise), 1)
            weights = self.optical_head(features).float().tanh()
            detail = sum(
                k * v for k, v in zip(weights.chunk(4, 1), (fine, broad, dx, dy), strict=True)
            )
            strength = torch.maximum(widths, offsets.abs().amax(1, keepdim=True)).clamp_max(1)
            z = z + strength * detail
        if return_base:
            if not return_gat:
                raise ValueError("The pre-optics reference uses GAT coordinates")
            return z, base
        return z if return_gat else signed_gat(z, self.shot, self.read, inverse=True)
