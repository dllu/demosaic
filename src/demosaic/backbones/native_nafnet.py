"""Native NAFNet-SIDD with finite spatial channel statistics (third_party/nafnet)."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        y = F.layer_norm(x.permute(0, 2, 3, 1), (len(self.weight),), self.weight, self.bias, 1e-6)
        return y.to(x.dtype).permute(0, 3, 1, 2)


class LocalMean(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.window = window

    def forward(self, x):
        h, w = x.shape[-2:]
        k = (min(h, self.window), min(w, self.window))
        return F.avg_pool2d(x, k, stride=k, ceil_mode=True, count_include_pad=False)


def gate(x):
    a, b = x.chunk(2, 1)
    return a * b


class NAFBlock(nn.Module):
    def __init__(self, width, window):
        super().__init__()
        self.norm1, self.norm2 = ChannelNorm(width), ChannelNorm(width)
        self.conv1 = nn.Conv2d(width, width * 2, 1)
        self.conv2 = nn.Conv2d(width * 2, width * 2, 3, padding=1, groups=width * 2)
        self.conv3 = nn.Conv2d(width, width, 1)
        self.sca = nn.Sequential(LocalMean(window), nn.Conv2d(width, width, 1))
        self.conv4, self.conv5 = nn.Conv2d(width, width * 2, 1), nn.Conv2d(width, width, 1)
        self.beta = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x, condition=None):
        normalized = self.norm1(x)
        if condition is not None:
            gain, bias = self.film(condition).to(x.dtype).chunk(2, 1)
            normalized = normalized * (1 + gain[:, :, None, None]) + bias[:, :, None, None]
        p = gate(self.conv2(self.conv1(normalized)))
        weight = self.sca(p)
        if weight.shape[-2:] != (1, 1):
            weight = F.interpolate(
                weight, scale_factor=self.sca[0].window, mode="bilinear", align_corners=False
            )
            weight = weight[..., : p.shape[-2], : p.shape[-1]]
        y = x + self.conv3(p * weight) * self.beta.to(x.dtype)
        return y + self.conv5(gate(self.conv4(self.norm2(y)))) * self.gamma.to(x.dtype)


class ConditionedStage(nn.Sequential):
    """One modulation per scale, keeping the original block names and hooks."""

    def forward(self, x, condition):
        for i, block in enumerate(self):
            x = block(x, condition) if i == 0 else block(x)
        return x


class NativeNAFTrunk(nn.Module):
    divisor = 16

    def __init__(self):
        super().__init__()
        self.intro = nn.Conv2d(3, 64, 3, padding=1)
        self.ending = nn.Conv2d(64, 3, 3, padding=1)
        self.encoders, self.downs, self.decoders, self.ups = [nn.ModuleList() for _ in range(4)]
        for i, count in enumerate((2, 2, 4, 8)):
            c = 64 << i
            self.encoders.append(nn.Sequential(*(NAFBlock(c, 128 >> i) for _ in range(count))))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, stride=2))
        self.middle_blks = nn.Sequential(*(NAFBlock(1024, 8) for _ in range(12)))
        for i in (3, 2, 1, 0):
            c = 64 << i
            self.ups.append(
                nn.Sequential(nn.Conv2d(2 * c, 4 * c, 1, bias=False), nn.PixelShuffle(2))
            )
            self.decoders.append(nn.Sequential(NAFBlock(c, 128 >> i), NAFBlock(c, 128 >> i)))

    def enable_stage_film(self):
        def convert(stage):
            width = len(stage[0].norm1.weight)
            layer = nn.Linear(64, 2 * width)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            stage[0].film = layer
            return ConditionedStage(*stage)

        self.encoders = nn.ModuleList(convert(s) for s in self.encoders)
        self.middle_blks = convert(self.middle_blks)
        self.decoders = nn.ModuleList(convert(s) for s in self.decoders)

    def forward(self, features, *condition):
        skips = []
        for stage, down in zip(self.encoders, self.downs, strict=True):
            features = stage(features, *condition).clamp(-32, 32)
            skips.append(features)
            features = down(features)
        features = self.middle_blks(features, *condition).clamp(-32, 32)
        for up, stage, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            features = stage(up(features) + skip, *condition).clamp(-32, 32)
        # Bounded local features keep an unusual Bayer crop from setting the
        # gradient scale of the RGB head for an entire optimizer batch.
        return features.tanh()

    def embed(self, x):
        return self.intro(x)

    def residual(self, x):
        return self.ending(x)
