"""Bounded-support Restormer and X-Restormer. Upstream notices are in third_party/."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelNorm(nn.Module):
    def __init__(self, width, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        if bias:
            self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        if hasattr(self, "bias"):
            y = F.layer_norm(x, (len(self.weight),), self.weight, self.bias)
        else:
            # The blind Gaussian donor divides by the centered standard
            # deviation but preserves the uncentered input in the numerator.
            variance = x.float().var(-1, unbiased=False, keepdim=True)
            y = x * torch.rsqrt(variance + 1e-5) * self.weight
        return y.to(x.dtype).permute(0, 3, 1, 2)


class Norm(nn.Module):
    def __init__(self, width, bias):
        super().__init__()
        self.body = ChannelNorm(width, bias)

    def forward(self, x):
        return self.body(x)


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = int(2.66 * width)
        self.project_in = nn.Conv2d(width, hidden * 2, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, width, 1, bias=False)

    def forward(self, x):
        p, q = self.dwconv(self.project_in(x)).chunk(2, 1)
        return self.project_out(F.gelu(p) * q)


class ChannelAttention(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        self.heads, self.window = heads, window
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(width, width * 3, 1, bias=False)
        self.qkv_dwconv = nn.Conv2d(
            width * 3, width * 3, 3, padding=1, groups=width * 3, bias=False
        )
        self.project_out = nn.Conv2d(width, width, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        sy, sx = min(h, self.window), min(w, self.window)
        qkv = self.qkv_dwconv(self.qkv(x))
        py, px = -h % sy, -w % sx
        if py or px:
            qkv = F.pad(qkv, (0, px, 0, py))
        ny, nx = (h + py) // sy, (w + px) // sx
        q, k, v = (
            qkv.reshape(b, 3, self.heads, c // self.heads, ny, sy, nx, sx)
            .permute(1, 0, 4, 6, 2, 3, 5, 7)
            .reshape(3, b * ny * nx, self.heads, c // self.heads, sy * sx)
            .unbind()
        )
        # FP32 norms also keep a completely black detector window finite in FP16.
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(v.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(v.dtype)
        mix = ((q @ k.transpose(-2, -1)).float() * self.temperature).softmax(-1).to(v.dtype)
        y = (mix @ v).reshape(b, ny, nx, self.heads, c // self.heads, sy, sx)
        y = y.permute(0, 3, 4, 1, 5, 2, 6).reshape(b, c, ny * sy, nx * sx)
        return self.project_out(y[..., :h, :w])


class RelativePosition(nn.Module):
    def __init__(self):
        super().__init__()
        self.rel_height = nn.Parameter(torch.randn(23, 16) * 0.25)
        self.rel_width = nn.Parameter(torch.randn(23, 16) * 0.25)
        relative = 11 - torch.arange(8)[:, None] + torch.arange(12)[None, :]
        self.register_buffer("iy", relative.repeat_interleave(8, 0), persistent=False)
        self.register_buffer("ix", relative.repeat(8, 1), persistent=False)
        basis = torch.eye(12)
        self.register_buffer(
            "keys",
            torch.cat((basis.repeat_interleave(12, 0), basis.repeat(12, 1)), -1),
            persistent=False,
        )

    def forward(self, q, k, v):
        # Encode the two separable relative logit terms as 24 additional dot
        # product coordinates. SDPA then needs no dense per-window bias tensor.
        vals = []
        for table, indices in ((self.rel_height, self.iy), (self.rel_width, self.ix)):
            full = q @ table.T
            vals.append(full.gather(-1, indices.expand_as(full[..., :12])))
        query = torch.cat((q, *vals), -1)
        key = torch.cat((k, self.keys.to(k.dtype).expand(*k.shape[:-2], -1, -1)), -1)
        return F.scaled_dot_product_attention(query, key, F.pad(v, (0, 24)), scale=1.0)[..., :16]


class SpatialAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Conv2d(width, heads * 16 * 3, 1, bias=False)
        self.project_out = nn.Conv2d(heads * 16, width, 1, bias=False)
        self.rel_pos_emb = RelativePosition()

    def forward(self, x):
        b, _, h, w = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=1)
        ny, nx = h // 8, w // 8
        q = q.reshape(b, self.heads, 16, ny, 8, nx, 8).permute(0, 3, 5, 1, 4, 6, 2)
        q = q.reshape(-1, self.heads, 64, 16)

        def neighborhoods(t):
            if torch.onnx.is_in_onnx_export():
                # The legacy exporter cannot lower Tensor.unfold on a padded
                # intermediate. im2col maps to the same 12x12 neighborhoods.
                cols = F.unfold(t, kernel_size=12, stride=8, padding=2)
                return (
                    cols.reshape(b, self.heads, 16, 144, ny, nx)
                    .permute(0, 4, 5, 1, 3, 2)
                    .reshape(-1, self.heads, 144, 16)
                )
            t = F.pad(t, (2, 2, 2, 2)).unfold(2, 12, 8).unfold(3, 12, 8)
            t = t.reshape(b, self.heads, 16, ny, nx, 12, 12).permute(0, 3, 4, 1, 5, 6, 2)
            return t.reshape(-1, self.heads, 144, 16)

        y = self.rel_pos_emb(q * 0.25, neighborhoods(k), neighborhoods(v))
        y = y.reshape(b, ny, nx, self.heads, 8, 8, 16).permute(0, 3, 6, 1, 4, 2, 5)
        return self.project_out(y.reshape(b, -1, h, w))


class Block(nn.Module):
    def __init__(self, width, level, spatial):
        super().__init__()
        self.spatial = spatial
        attention = ChannelAttention(width, 2**level, 128 >> level)
        self.norm1, self.norm2 = Norm(width, spatial), Norm(width, spatial)
        if spatial:
            self.channel_attn, self.channel_ffn = attention, FeedForward(width)
            self.norm3, self.norm4 = Norm(width, True), Norm(width, True)
            self.spatial_attn, self.spatial_ffn = (
                SpatialAttention(width, 2**level),
                FeedForward(width),
            )
        else:
            self.attn, self.ffn = attention, FeedForward(width)

    def forward(self, x):
        if self.spatial:
            x = x + self.channel_attn(self.norm1(x))
            x = x + self.channel_ffn(self.norm2(x))
            x = x + self.spatial_attn(self.norm3(x))
            return x + self.spatial_ffn(self.norm4(x))
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class Resample(nn.Module):
    def __init__(self, width, down):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width // 2 if down else width * 2, 3, padding=1, bias=False),
            nn.PixelUnshuffle(2) if down else nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class RestormerTrunk(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        counts = (2, 4, 4, 4) if spatial else (4, 6, 6, 8)
        self.divisor = 64 if spatial else 8

        def stage(level, tail=False, count=None):
            width = 96 if tail else 48 << level
            return nn.Sequential(
                *(Block(width, level, spatial) for _ in range(count or counts[level]))
            )

        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        self.encoder_level1, self.encoder_level2, self.encoder_level3 = [stage(i) for i in range(3)]
        self.down1_2, self.down2_3, self.down3_4 = [Resample(48 << i, True) for i in range(3)]
        self.latent = stage(3)
        self.up4_3, self.up3_2, self.up2_1 = [Resample(48 << i, False) for i in (3, 2, 1)]
        self.reduce_chan_level3 = nn.Conv2d(384, 192, 1, bias=False)
        self.reduce_chan_level2 = nn.Conv2d(192, 96, 1, bias=False)
        self.decoder_level3, self.decoder_level2 = stage(2), stage(1)
        self.decoder_level1, self.refinement = stage(0, True), stage(0, True, 4)
        self.output = nn.Conv2d(96, 3, 3, padding=1, bias=False)

    def forward(self, features):
        s1 = self.encoder_level1(features)
        s2 = self.encoder_level2(self.down1_2(s1))
        s3 = self.encoder_level3(self.down2_3(s2))
        latent = self.latent(self.down3_4(s3))
        y = self.decoder_level3(self.reduce_chan_level3(torch.cat((self.up4_3(latent), s3), 1)))
        y = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(y), s2), 1)))
        return self.refinement(self.decoder_level1(torch.cat((self.up2_1(y), s1), 1)))

    def embed(self, x):
        return self.patch_embed.proj(x)

    def residual(self, x):
        return self.output(x)
