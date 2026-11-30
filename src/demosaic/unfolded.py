"""Packed RGGB restoration with physical scaling and two noisy Bayer updates."""

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import malvar
from .prior import wiener_packed


def reflect(value, vertical, horizontal):
    value = torch.where(vertical, value.flip((-2,)), value)
    return torch.where(horizontal, value.flip((-1,)), value)


def canonical_phases(value, vertical, horizontal):
    # Reflect both the pixel lattice and each 2x2 Bayer cell.
    value = torch.where(vertical, value[:, [2, 3, 0, 1]].flip((-2,)), value)
    return torch.where(horizontal, value[:, [1, 0, 3, 2]].flip((-1,)), value)


def anchored_gat(raw, shot, read):
    # Rationalized (G(y)-G(0))/(G(1)-G(0)), including pure read and ADC data.
    q = read + 0.375 * shot.square()
    zero = q.sqrt()
    y = torch.maximum(raw, -q / shot.clamp_min(1e-20))
    scale = (shot + q).sqrt() + zero
    return torch.where(
        shot > 0, y * scale / ((shot * y + q).clamp_min(0).sqrt() + zero).clamp_min(1e-20), raw
    )


def haar(value):
    a, b, c, d = F.pixel_unshuffle(value, 2).unflatten(1, (-1, 4)).unbind(2)
    return torch.cat((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), 1) * 0.5


def inverse_haar(bands):
    a, b, c, d = bands.chunk(4, 1)
    phases = torch.stack((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), 2)
    return F.pixel_shuffle(phases.flatten(1, 2), 2) * 0.5


class WaveProx(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.reduce = nn.Conv2d(width * 4, width * 2, 1)
        self.mix = nn.Conv2d(width * 2, width * 2, 5, padding=2, groups=width * 2)
        self.expand = nn.Conv2d(width, width * 4, 1)
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.update = nn.Conv2d(width, 12, 1)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, features):
        h, w = features.shape[-2:]
        field = F.pad(features, (0, w % 2, 0, h % 2), mode="replicate")
        a, b = self.mix(self.reduce(haar(field))).chunk(2, 1)
        field = inverse_haar(self.expand(F.silu(a) * b))[..., :h, :w]
        features = features + F.silu(self.spatial(features) + field)
        return features, self.update(features)


def preview_shape(height, width, limit):
    if limit == 32:
        return min(limit, height), min(limit, width)
    scale = min(1.0, limit / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def scene_preview(packed, colors, wb, matrix, limit=32):
    # Anti-alias before exposure normalization. Preserve signed RAW until the display transform.
    size = preview_shape(*packed.shape[-2:], limit)
    raw = F.adaptive_avg_pool2d(packed.float(), size)
    weights = F.one_hot(colors, 3).transpose(1, 2).float()
    camera = (weights @ raw.flatten(2)) / weights.sum(-1, keepdim=True)
    camera = camera * wb[..., None]
    rgb = (matrix @ camera).unflatten(-1, size).clamp_min(0)
    gain = 0.18 / rgb.mean((1, 2, 3), keepdim=True).clamp_min(1 / 4096)
    return torch.log1p((rgb * gain).clamp_max(16)) / 2.83321334


class PackedUnfolded(nn.Module):
    def __init__(self, width, multiscale=False):
        super().__init__()
        self.multiscale = MultiscaleProx(width) if multiscale else None
        self.stem = nn.Conv2d(16, width, 3, padding=1)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.film = nn.Conv2d(32, width * 2, 1)
        self.metadata = nn.Linear(12, width)
        self.stages = nn.ModuleList(WaveProx(width) for _ in range(2))
        self.innovation = nn.Conv2d(4, width, 1)
        self.log_prior_sd = nn.Parameter(torch.full((2,), -7.0))
        self.register_buffer("rggb", torch.tensor([[0, 1, 1, 2]]), persistent=False)
        self.register_buffer(
            "sample", F.one_hot(self.rggb[0], 3).T.reshape(3, 4, 1, 1).float(), persistent=False
        )

    def forward(self, packed, variance, colors, wb, matrix, shot, read, embedding=None):
        device = packed.device
        with torch.autocast(device.type, enabled=False):
            packed, variance = packed.float(), variance.float()
            if wb is None:
                wb = packed.new_ones((len(packed), 3))
            if matrix is None:
                matrix = torch.eye(3, device=device)[None].expand(len(packed), -1, -1)
            wb = wb.expand(len(packed), -1)
            matrix = matrix.expand(len(packed), -1, -1)
            position = (colors == 0).int().argmax(1).reshape(-1, 1, 1, 1)
            vertical, horizontal = position >= 2, position % 2 == 1
            raw = canonical_phases(packed, vertical, horizontal)
            var = canonical_phases(variance, vertical, horizontal)
            shot = torch.as_tensor(shot, device=device, dtype=torch.float32).reshape(-1, 1, 1, 1)
            read = torch.as_tensor(read, device=device, dtype=torch.float32).reshape(-1, 1, 1, 1)
            stabilized = anchored_gat(raw, shot, read)
            if self.multiscale is None:
                prior = wiener_packed(raw, var, 5)
            else:
                prior, var = multiscale_prior(raw, shot, read)
            base = malvar(prior, self.rggb.expand(len(raw), -1), wb)
            state = F.pixel_unshuffle(base, 2).unflatten(1, (3, 4))
            sd = (var + (1 / 65535) ** 2).sqrt()
            inp = torch.cat((stabilized, raw, sd * 32, ((raw - prior) / sd).clamp(-8, 8)), 1)
            scale = (
                0.008
                + 0.12 * prior.clamp(0, 1).mean(1, keepdim=True)
                + 2 * sd.mean(1, keepdim=True)
            )
        if embedding is None:
            embedding = self.encoder(scene_preview(packed, colors, wb, matrix))
        gain, bias = self.film(embedding).chunk(2, 1)
        features = (
            self.stem(inp) * (1 + gain)
            + bias
            + self.metadata(torch.cat((wb, matrix.flatten(1)), 1))[..., None, None]
        )
        if self.multiscale is not None:
            features = self.multiscale(features)
        for i, stage in enumerate(self.stages):
            features, correction = stage(features)
            state = state + correction.float().unflatten(1, (3, 4)) * scale[:, None]
            residual = raw - (state * self.sample).sum(1)
            # Saturated observations are lower bounds. A noisy site gets a soft update.
            residual = torch.where(raw >= 1 - 1 / 65535, residual.clamp_min(0), residual)
            tau2 = self.log_prior_sd[i].exp().square()
            delta = residual * (tau2 / (var + tau2))
            state = state + delta[:, None] * self.sample
            if i == 0:
                features = features + self.innovation((residual / sd).clamp(-8, 8))
        return reflect(F.pixel_shuffle(state.flatten(1, 2), 2), vertical, horizontal)


class ExportE4M3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale):
        return (value.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale

    @staticmethod
    def symbolic(g, value, scale):
        zero = g.op("Cast", g.op("Constant", value_t=torch.tensor(0.0)), to_i=17)
        code = g.op("QuantizeLinear", value, scale, zero)
        return g.op("DequantizeLinear", code, scale, zero)


def scaled_e4m3(value, amax):
    # E4M3FN is finite up to 448. Calibration stays fixed for all tiles.
    scale = amax.clamp_min(1e-12) / 448.0
    if torch.onnx.is_in_onnx_export():
        return ExportE4M3.apply(value.float(), scale).to(value.dtype)
    quantized = (value.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    return value + (quantized.to(value.dtype) - value).detach()


class CalibratedConv(nn.Conv2d):
    """Portable static E4M3 Q/DQ replay for ModelOpt-trained hidden convolutions."""

    def __init__(self, layer):
        super().__init__(layer.in_channels, layer.out_channels, layer.kernel_size)
        self.register_buffer("input_amax", torch.ones(()))
        self.register_buffer("weight_amax", torch.ones(()))

    def forward(self, value):
        return self._conv_forward(
            scaled_e4m3(value, self.input_amax),
            scaled_e4m3(self.weight, self.weight_amax),
            self.bias,
        )


def enable_calibrated_hidden(model):
    for stage in model.stages:
        for key in ("reduce", "expand"):
            setattr(stage, key, CalibratedConv(getattr(stage, key)))


class MultiscaleProx(nn.Module):
    """Invertible subbands carry signed detail down to 1/16 sensor resolution."""

    def __init__(self, width):
        super().__init__()
        from .model import GatedBlock

        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for i in range(3):
            channels = width * (1 + i)
            next_channels = width * (2 + i)
            self.down.append(
                nn.Sequential(nn.Conv2d(4 * channels, next_channels, 1), GatedBlock(next_channels))
            )
            self.up.append(
                nn.Sequential(GatedBlock(next_channels), nn.Conv2d(next_channels, 4 * channels, 1))
            )
        self.center = nn.Sequential(GatedBlock(4 * width), GatedBlock(4 * width))
        self.gain = nn.Parameter(torch.full((1, width, 1, 1), 0.1))

    def forward(self, value):
        h, w = value.shape[-2:]
        x = F.pad(value, (0, -w % 8, 0, -h % 8), mode="replicate")
        skips = []
        for layer in self.down:
            skips.append(x)
            x = layer(haar(x))
        x = self.center(x)
        for layer, skip in zip(reversed(self.up), reversed(skips)):
            x = skip + inverse_haar(layer(x))
        return value + self.gain * (x[..., :h, :w] - value)


class SceneDino(nn.Module):
    """Single, exposure-normalized full-scene DINOv3 pass for global FiLM."""

    def __init__(self, config):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(config.dino_model, revision=config.dino_revision)
        self.backbone.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.project = nn.Linear(32, 32)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, preview):
        with torch.no_grad():
            h, w = preview.shape[-2:]
            preview = F.pad(preview, (0, -w % 32, 0, -h % 32), mode="replicate")
            stages = self.backbone(
                (preview - self.mean) / self.std, output_hidden_states=True
            ).hidden_states[1:]
            pooled = [
                F.adaptive_avg_pool1d(stage.float().mean((-2, -1))[:, None], 8).flatten(1)
                for stage in stages
            ]
        return self.project(torch.cat(pooled, 1))[..., None, None]


def multiscale_prior(raw, shot, read):
    """Filter flat fields with variance estimated from neighbours, including black read samples."""

    def avg(value, window):
        r = window // 2
        value = F.pad(value, (r, r, r, r), mode="replicate")
        return F.avg_pool2d(F.avg_pool2d(value, (1, window), stride=1), (window, 1), stride=1)

    mean = avg(raw, 5)
    var = shot * mean.clamp_min(0) + read
    # Consistent units for Poisson-dominated edges and flat, nearly black phases.
    est = raw
    for window in (5, 13, 31):
        local = avg(raw, window)
        power = (avg(raw.square(), window) - local.square()).clamp_min(0)
        noise = shot * local.clamp_min(0) + read
        ratio = (power / (noise + 1e-12)).mean(1, keepdim=True)
        gain = ((ratio - 1.15) / ratio.clamp_min(1e-6)).clamp(0, 1)
        if window == 5:
            est = local + gain * (raw - local)
        else:
            support = ((1.65 - ratio) / 0.50).clamp(0, 1)
            est = torch.lerp(est, local, support)
    return torch.where(shot + read > 0, est, raw), var
