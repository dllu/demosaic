"""Optional low-resolution context for the conditioned NAFNet bottleneck."""

import torch
from torch import nn


class TileAttention(nn.Module):
    """One global head on 1/16 features. The zero output starts as an exact identity."""

    def __init__(self, channels=1024, width=32):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.project = nn.Linear(channels, 3 * width, bias=False)
        self.output = nn.Linear(width, channels, bias=False)
        self.scale = width**-0.5
        nn.init.zeros_(self.output.weight)

    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)
        q, k, v = self.project(self.norm(tokens)).chunk(3, -1)
        weights = torch.softmax((q * self.scale) @ k.transpose(1, 2), dim=-1)
        delta = self.output(weights @ v).transpose(1, 2).reshape_as(x)
        return x + delta.to(x.dtype)


def attach_context(model, version):
    if (
        version != "attention32-v1"
        or not hasattr(model, "sensor_film")
        or hasattr(model, "tile_context")
    ):
        raise ValueError("Expected one attention head after stage conditioning")
    if len(model.backbone.encoders) != 4:
        raise ValueError("Expected 1/16 bottleneck")
    model.backbone.middle_blks.add_module("context", TileAttention())
    model.tile_context = version
