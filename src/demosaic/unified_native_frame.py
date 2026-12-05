"""An end-to-end sensor-frame DRUNet initialized from the packaged 64k attention model."""

from contextlib import nullcontext

import torch
from torch import nn

from .native_spectrum import measurement_features
from .unified_frame import FrameUnifiedGAT


class NativeFrameGAT(FrameUnifiedGAT):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(30, 32, 3, padding=1)
        self.use_spectrum = True

    def initialize_attention(self, state):
        # All pretrained condition and restoration coefficients keep their locations.
        weight = self.stem.weight.detach().new_zeros(self.stem.weight.shape)
        weight[:, :21].copy_(state["stem.weight"])
        self.load_state_dict({**state, "stem.weight": weight})

    def restore_sensor(
        self,
        sites,
        metadata,
        anchor,
        span,
        noise,
        packed,
        z,
        colors,
        flow,
        blur,
        cutoff,
        shot,
        read,
        *,
        spectral_cues=None,
    ):
        if spectral_cues is not None:
            bands = spectral_cues
        else:
            bands = (
                measurement_features(
                    z, colors, packed >= cutoff, noise, getattr(self, "color_gate", "two-sided")
                )
                if self.use_spectrum
                else sites.new_zeros(len(sites), 9, *sites.shape[-2:])
            )
        # The attention features are used only by the training-time semantic loss.
        latent = []
        handle = None
        if self.training:
            handle = self.backbone.m_body.register_forward_hook(
                lambda module, args, y: latent.append(y)
            )
        try:
            with (
                torch.autocast("cuda", torch.bfloat16)
                if self.training and sites.is_cuda
                else nullcontext()
            ):
                rgb, _ = super().restore_sensor(
                    torch.cat((sites, bands), 1),
                    metadata,
                    anchor,
                    span,
                    noise,
                    packed,
                    z,
                    colors,
                    flow,
                    blur,
                    cutoff,
                    shot,
                    read,
                )
        finally:
            if handle is not None:
                handle.remove()
        return rgb, latent[0] if latent else None
