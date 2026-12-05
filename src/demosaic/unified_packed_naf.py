"""A reversible two-by-two phase arrangement before the expensive NAF stages."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .unified_naf import SensorNAF


class PackedSensorNAF(SensorNAF):
    def __init__(self):
        super().__init__()
        self.native_features = nn.Conv2d(39, 16, 3, padding=1)
        self.stem = nn.Conv2d(4 * 16, 48, 1)
        self.head = nn.Sequential(nn.Conv2d(48, 4 * 16, 1), nn.PixelShuffle(2))
        self.output = nn.Conv2d(16, 6, 3, padding=1)
        nn.init.normal_(self.output.weight, std=0.0005)
        nn.init.zeros_(self.output.bias)

    def neural(self, sites, bands, metadata):
        h, w = sites.shape[-2:]
        pad = (0, -w % 16, 0, -h % 16)
        if any(pad):
            sites, bands = (F.pad(t, pad, mode="replicate") for t in (sites, bands))
        with (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.training and sites.is_cuda
            else nullcontext()
        ):
            native = self.native_features(sites)
            features, latent = super().neural(
                F.pixel_unshuffle(native, 2), F.avg_pool2d(bands, 2), metadata
            )
            return self.output(native + features)[..., :h, :w], latent
