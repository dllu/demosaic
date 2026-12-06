"""Native gated convolutions with pretrained X-Restormer attention at 1/8 and 1/16."""

from itertools import pairwise

from torch import nn
from torch.nn import functional as F

from .native_nafnet import NAFBlock
from .restormer import Block


class NativeNAFXTrunk(nn.Module):
    divisor = 16

    def __init__(self):
        super().__init__()
        widths = (32, 64, 96, 192, 384)
        self.intro = nn.Conv2d(3, widths[0], 3, padding=1)
        self.output = nn.Conv2d(widths[0], 3, 3, padding=1)
        self.downs = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in pairwise(widths))
        self.ups = nn.ModuleList(
            nn.Sequential(nn.Conv2d(b, 4 * a, 1), nn.PixelShuffle(2)) for a, b in pairwise(widths)
        )

        def attention(width, donor_level, window):
            layers = nn.Sequential(*(Block(width, donor_level, True) for _ in range(4)))
            for block in layers:
                block.channel_attn.window = window
            return layers

        def stages():
            shallow = [NAFBlock(c, 128 >> i) for i, c in enumerate(widths[:3])]
            return nn.ModuleList([*shallow, attention(192, 2, 16)])

        self.enc, self.dec = stages(), stages()
        self.latent = attention(384, 3, 8)

    def load_attention_donor(self, state):
        for target, prefix in (
            (self.enc[-1], "encoder_level3."),
            (self.dec[-1], "decoder_level3."),
            (self.latent, "latent."),
        ):
            target.load_state_dict(
                {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)},
                strict=True,
            )

    @staticmethod
    def deep(stage, x):
        # Pad only the low-resolution feature grid to the donor's query window.
        h, w = x.shape[-2:]
        if h % 8 or w % 8:
            x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="replicate")
        return stage(x)[..., :h, :w]

    def forward(self, x):
        skips = []
        for i, (enc, down) in enumerate(zip(self.enc, self.downs, strict=True)):
            x = self.deep(enc, x) if i == 3 else enc(x)
            skips.append(x)
            x = down(x)
        x = self.deep(self.latent, x)
        for i in range(3, -1, -1):
            x = self.ups[i](x) + skips[i]
            x = self.deep(self.dec[i], x) if i == 3 else self.dec[i](x)
        return x

    def embed(self, x):
        return self.intro(x)

    def residual(self, x):
        return self.output(x)
