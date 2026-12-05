"""A single encoder-decoder from signed generalized Anscombe Bayer samples to camera RGB."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F


def signed_gat(value, shot, read, *, inverse=False):
    """White-normalized centered GAT, extended bijectively below its square-root endpoint.

    For shot a, read variance b and c=b+3a²/8, the positive branch is the conventional
    GAT centered at black and divided by its value at white. The signed square root
    applies to a*x+c. Rationalized differences avoid cancellation as a tends to zero.
    A clean target is transformed directly, so the inverse here is algebraic.
    """
    with torch.autocast(value.device.type, enabled=False):
        x = value if value.dtype == torch.float64 else value.float()
        a = torch.as_tensor(shot, device=x.device, dtype=x.dtype).reshape(-1, 1, 1, 1)
        b = torch.as_tensor(read, device=x.device, dtype=x.dtype).reshape(-1, 1, 1, 1)
        c = b + 0.375 * a.square()
        baseline = c.sqrt()
        white = (a + c).sqrt() + baseline
        safe_a = torch.where(a > 0, a, 1)
        safe_white = torch.where(a > 0, white, 1)
        if inverse:
            shift = x * (a / safe_white)
            root = shift + baseline
            linear = torch.where(
                root >= 0, x * ((shift + 2 * baseline) / safe_white), -(root.square() + c) / safe_a
            )
            return torch.where(a > 0, linear, x)
        argument = a * x + c
        root = argument.abs().sqrt()
        denominator = (root + baseline).clamp_min(torch.finfo(x.dtype).tiny)
        result = torch.where(
            argument >= 0, x * (white / denominator), -(root + baseline) * (white / safe_a)
        )
        return torch.where(a > 0, result, x)


class GatedBlock(nn.Module):
    """Spatial convolution and a learned channel gate at the same feature resolution."""

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Conv2d(width, 2 * width, 3, padding=1)
        self.output = nn.Conv2d(width, width, 1)
        self.scale = nn.Parameter(torch.full((width, 1, 1), 0.2))

    def forward(self, features):
        value, gate = self.mix(features).chunk(2, 1)
        return features + self.scale * self.output(value * gate.sigmoid())


class WindowAttention(nn.Module):
    """Spatial self-attention across 128 sensor pixels at the coarsest resolution."""

    def __init__(self, width, window=8):
        super().__init__()
        self.window = window
        self.heads = width // 32
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, features):
        batch, channels, height, width = features.shape
        win = self.window
        x = F.pad(features, (0, -width % win, 0, -height % win), mode="replicate")
        nh, nw = x.shape[-2] // win, x.shape[-1] // win
        tokens = (
            x.reshape(batch, channels, nh, win, nw, win)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(-1, win * win, channels)
        )
        q, k, v = (
            self.qkv(self.norm(tokens))
            .reshape(-1, win * win, 3, self.heads, channels // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(tokens)
        out = (
            self.proj(attended)
            .reshape(batch, nh, nw, win, win, channels)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape_as(x)
        )
        return features + out[:, :, :height, :width]


def stage(width, blocks):
    return nn.Sequential(*(GatedBlock(width) for _ in range(blocks)))


class UnifiedGAT(nn.Module):
    """One U-shaped network, one RGB projection and an analytic radiometric inverse."""

    def __init__(self, *, noise_contrasts=False):
        super().__init__()
        self.noise_contrasts = noise_contrasts
        widths = (40, 64, 96, 128)
        self.stem = nn.Conv2d(25, widths[0], 3, padding=1)
        self.encoder = nn.ModuleList(stage(w, count) for w, count in zip(widths[:3], (2, 2, 3)))
        self.down = nn.ModuleList(
            nn.Conv2d(a, b, 2, stride=2) for a, b in itertools.pairwise(widths)
        )
        self.middle = nn.Sequential(
            GatedBlock(128), WindowAttention(128), GatedBlock(128), GatedBlock(128)
        )
        self.up = nn.ModuleList(
            nn.Sequential(nn.Conv2d(b, a * 4, 1), nn.PixelShuffle(2))
            for a, b in reversed(list(itertools.pairwise(widths)))
        )
        self.decoder = nn.ModuleList(
            stage(w, count) for w, count in zip(reversed(widths[:3]), (2, 2, 2))
        )
        self.rgb = nn.Conv2d(widths[0], 12, 3, padding=1)
        nn.init.normal_(self.rgb.weight, std=0.001)
        nn.init.zeros_(self.rgb.bias)
        self.shot, self.read = 0.0, 0.0

    def set_noise(self, shot, read):
        self.shot, self.read = shot, read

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
        return_gat=False,
    ):
        b, _, h, w = packed.shape
        colors = colors.reshape(-1, 4).expand(b, -1)

        def planes(v):
            return v.expand(b, -1, h, w)

        shot, read = (
            torch.as_tensor(v, dtype=torch.float32, device=packed.device)
            .reshape(-1, 1, 1, 1)
            .expand(b, 1, 1, 1)
            for v in (self.shot, self.read)
        )
        z = signed_gat(packed, shot, read)
        if lens_offsets is None:
            aligned = z
            geometry = packed.new_zeros(b, 4, h, w)
        else:
            from .bayer_geometry import rectified_phases

            aligned = rectified_phases(z, colors, lens_offsets)
            geometry = F.avg_pool2d(lens_offsets, 2)
        if prior_present is None:
            prior_present = packed.new_full((b, 1, 1, 1), float(lens_offsets is not None))
        order = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(z)
        native = z.gather(1, order)
        corrected = aligned.gather(1, order)
        # The two greens remain distinct throughout the learned input representation.
        wbs = packed.new_ones(b, 3) if wb is None else wb.reshape(-1, 3).expand(b, -1)
        noise = torch.cat((shot.sqrt() * 15, read.clamp_min(0).sqrt() * 140), 1)
        anchors = torch.cat(
            (corrected[:, :1], corrected[:, 1:3].mean(1, keepdim=True), corrected[:, 3:]), 1
        )
        evidence = anchors
        if self.noise_contrasts:
            # Convert local GAT differences to approximate detector standard deviations. The
            # conditioning has three channels at every CFA phase layout and adds no learned layer.
            base = read + 0.375 * shot.square()
            sigma = torch.where(shot > 0, ((shot + base).sqrt() + base.sqrt()) / 2, read.sqrt())
            mean = F.avg_pool2d(anchors, 7, 1, 3, count_include_pad=False)
            evidence = torch.asinh((anchors - mean) / (sigma + 0.0008)) * 0.33
        features = torch.cat(
            (
                native,
                corrected,
                geometry * 0.25,
                planes(colors[:, :, None, None].float() - 1),
                planes(wbs[:, :, None, None].log2()),
                planes(noise),
                planes(prior_present),
                evidence,
            ),
            1,
        )
        features = F.pad(features, (0, -w % 8, 0, -h % 8), mode="replicate")
        x = self.stem(features.contiguous(memory_format=torch.channels_last))
        skips = []
        for block, down in zip(self.encoder, self.down):
            x = block(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = block(up(x) + skip)
        detail = self.rgb(x)[..., :h, :w].float().reshape(b, 3, 4, h, w)
        stabilized = F.pixel_shuffle((anchors[:, :, None] + detail).flatten(1, 2), 2)
        return stabilized if return_gat else signed_gat(stabilized, shot, read, inverse=True)
