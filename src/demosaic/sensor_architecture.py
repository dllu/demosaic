"""Experimental NAFNet variants. Architecture metadata is sufficient for strict EMA reload."""

import torch
from torch import nn
from torch.nn import functional as F

from .backbones.native_nafnet import NAFBlock
from .directional_nafnet import block_groups
from .sensor_decoder import SensorDecoder


class OverlappingMean(nn.Module):
    """96-pixel mean sampled every 32 pixels, factored over complete cells."""

    def __init__(self, level):
        super().__init__()
        self.window = 32 >> level

    def forward(self, x):
        cells = F.avg_pool2d(x, self.window, self.window)
        return F.avg_pool2d(cells, 3, 1, 1, count_include_pad=False)


@torch.no_grad()
def reduce_scales(trunk):
    """Join the eighth-resolution encoder and decoder without the 1/16 scale.

    Transfer the same subset of channels on both halves of each multiplicative
    gate. PixelShuffle groups four output phases, which must all be preserved.
    """
    stages = [*trunk.encoders[-1], *trunk.decoders[0]]
    if len(stages) != 6 or len(trunk.encoders) != 4:
        raise ValueError("Four scales require a selective student before FiLM")
    width = 384
    middle = []
    for source in stages:
        block = NAFBlock(width, 4)
        weights = {}
        for k, t in block.state_dict().items():
            v = source.state_dict()[k]
            for axis, size in enumerate(t.shape):
                if size == v.shape[axis]:
                    continue
                if v.shape[axis] == 1024 and size == 2 * width:
                    v = torch.cat([half.narrow(axis, 0, width) for half in v.chunk(2, axis)], axis)
                elif v.shape[axis] == 512 and size == width:
                    v = v.narrow(axis, 0, width)
                else:
                    raise ValueError(f"Unrecognized bottleneck tensor {k}")
            weights[k] = v
        block.load_state_dict(weights)
        middle.append(block)
    trunk.middle_blks = nn.Sequential(*middle)
    trunk.encoders = trunk.encoders[:-1]
    trunk.decoders = trunk.decoders[1:]
    trunk.downs = trunk.downs[:-1]
    trunk.ups = trunk.ups[1:]
    down = nn.Conv2d(256, width, 2, stride=2)
    down.weight.copy_(trunk.downs[-1].weight[:width])
    down.bias.copy_(trunk.downs[-1].bias[:width])
    trunk.downs[-1] = down
    up = nn.Conv2d(width, 4 * 256, 1, bias=False)
    up.weight.copy_(trunk.ups[0][0].weight[:, :width])
    trunk.ups[0][0] = up


def configure_sensor(model, spec):
    if (
        not isinstance(spec, dict)
        or set(spec) != {"version", "scales", "decoder"}
        or spec["version"] != "overlap96-v1"
        or spec["scales"] not in (4, 5)
        or spec["decoder"] not in ("base", "edges", "local", "context", "innovation")
        or hasattr(model, "sensor_film")
        or hasattr(model, "sensor_spec")
    ):
        raise ValueError("Invalid sensor architecture or initialization order")
    if spec["scales"] == 4:
        reduce_scales(model.backbone)
    model.sensor_spec = spec.copy()
    model.backbone.divisor = 32
    groups = block_groups(model)
    for index, stage in enumerate(groups):
        level = min(index, len(groups) - 1 - index)
        for block in stage:
            block.sca[0] = OverlappingMean(level)
    if spec["decoder"] == "innovation":
        from .innovation import InnovationDecoder

        # The matched control must initialize its shared heads identically.
        with torch.random.fork_rng(devices=[]):
            model.innovation = InnovationDecoder()
    elif spec["decoder"] != "base":
        model.sensor_decoder = SensorDecoder(spec["decoder"])
