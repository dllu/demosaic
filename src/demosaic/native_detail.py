"""Native NAFNet with the calibrated sub-black sensor model before both residual paths."""

import torch

from .native_optical import OpticalNAFNet


class DetailNAFNet(OpticalNAFNet):
    def __init__(self, likelihood):
        super().__init__()
        self.likelihood = likelihood

    def forward(
        self,
        packed,
        variance,
        colors,
        wb=None,
        matrix=None,
        *,
        saturation_cutoff=None,
        return_clean=False,
        **kwargs,
    ):
        with torch.autocast(packed.device.type, enabled=False):
            clean = self.likelihood.marginalize(packed, self.read)
            cutoff = self.saturation_cutoff if saturation_cutoff is None else saturation_cutoff
            cutoff = torch.as_tensor(cutoff, dtype=clean.dtype, device=clean.device)
            if cutoff.ndim == 1:
                cutoff = cutoff.reshape(1, -1, 1, 1)
            # Detect clipping using the original ADC codes, even near bright edges.
            cutoff = cutoff + (clean - packed)
        result = super().forward(
            clean, variance, colors, wb, matrix, saturation_cutoff=cutoff, **kwargs
        )
        return (result, clean) if return_clean else result
