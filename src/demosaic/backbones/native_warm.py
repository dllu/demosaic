"""Optional range-preserving NAF features and identity-initialized hybrid blocks."""

import torch
from torch import nn

from .native_nafnet import NAFBlock, NativeNAFTrunk


class AsinhNAFTrunk(NativeNAFTrunk):
    def __init__(self, pretrained):
        # Keep the original parameter names and weights; only the last feature transform differs.
        nn.Module.__init__(self)
        for name, module in pretrained.named_children():
            self.add_module(name, module)

    def forward(self, features):
        skips = []
        for stage, down in zip(self.encoders, self.downs, strict=True):
            features = stage(features).clamp(-32, 32)
            skips.append(features)
            features = down(features)
        features = self.middle_blks(features).clamp(-32, 32)
        for i, (up, stage, skip) in enumerate(
            zip(self.ups, self.decoders, reversed(skips), strict=True)
        ):
            features = stage(up(features) + skip)
            if i + 1 < len(self.decoders):
                features = features.clamp(-32, 32)
        return torch.asinh(features.float()).to(features.dtype)


def configure(model, *, naf_tail="tanh", shallow_blocks=1):
    if naf_tail not in {"asinh", "tanh"} or shallow_blocks not in (1, 2):
        raise ValueError("Unsupported native backbone configuration")
    if naf_tail == "asinh":
        if model.family != "nafnet":
            raise ValueError("The NAF feature transform requires the SIDD architecture")
        model.backbone = AsinhNAFTrunk(model.backbone)
    if shallow_blocks == 2:
        if model.family != "nafx":
            raise ValueError("Additional shallow blocks require the hybrid architecture")
        for stages in (model.backbone.enc, model.backbone.dec):
            for i, width in enumerate((32, 64, 96)):
                new = NAFBlock(width, 128 >> i).to(stages[i].beta)
                stages[i] = nn.Sequential(stages[i], new)
    model.custom_native_trunk = naf_tail == "asinh" or shallow_blocks == 2
    return model
