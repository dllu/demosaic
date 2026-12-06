"""Predict the support of measured angular bands in the same convolution as RGB."""

import torch
from torch import nn


@torch.no_grad()
def install_orientation_output(model):
    coordinates = getattr(model, "spectral_coordinates", None)
    if not (getattr(coordinates, "green_reference", False) and coordinates.directional_support):
        raise ValueError("Spatial orientation gains require the registered spectral coordinates")
    layer = model.backbone.m_tail
    if layer.out_channels != 3 or layer.bias is not None or hasattr(model.backbone, "optical_output"):
        raise ValueError("Spatial orientation gains require the ordinary three-channel RGB kernel")
    output = nn.Conv2d(
        layer.in_channels, 6, layer.kernel_size, stride=layer.stride, padding=layer.padding,
        dilation=layer.dilation, groups=layer.groups, bias=False, padding_mode=layer.padding_mode,
        device=layer.weight.device, dtype=layer.weight.dtype,
    )
    output.weight[:3].copy_(layer.weight)
    output.weight[3:].zero_()
    model.backbone.m_tail = output
    coordinates.orientation_output = True
