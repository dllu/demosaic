"""Training-only guidance. All references come from the current training microbatch."""

import torch
from torch import nn
from torch.nn import functional as F

from demosaic.unfolded import scaled_e4m3
from demosaic.unified_gat import signed_gat


def quality_teacher(expected, device):
    from demosaic.inference import load_checkpoint
    from demosaic.release_models import cached_checkpoint

    # Loading the teacher must not change student initialization or the sampling stream.
    with torch.random.fork_rng(devices=[]):
        model, _ = load_checkpoint(
            cached_checkpoint("quality"), device, tiled_inference=True, expected_sha256=expected
        )
    return model.requires_grad_(False).eval()


@torch.no_grad()
def quality_prediction(teacher, b):
    raw, shot, read = b["raw"], b["shot"], b["read"]
    variance = raw.clamp_min(0) * shot[:, None, None, None] + read[:, None, None, None]
    teacher.set_noise(shot, read)
    with torch.autocast(raw.device.type, dtype=torch.bfloat16, enabled=raw.is_cuda):
        result = teacher(raw, variance, b["colors"], b["wb"], b["matrix"])
    return signed_gat(result.float(), shot, read)


def lowpass(x):
    return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


def dual_risk(z, b, quality, directional):
    """Cross-fit the teacher preference on the other pair of independent reads."""
    if b["domain"] != "repeat" or len(z) != 4:
        raise ValueError("Need a four-read group")
    gt = signed_gat(b["target"], b["shot"], b["read"])
    scale = 0.004 + 0.35 * b["shot"][:, None, None, None].sqrt()

    def bands(t):
        coarse = lowpass(t.float())
        return torch.stack((coarse, t - coarse))

    y = bands(z)
    with torch.no_grad():
        q, d, g = map(bands, (quality, directional, gt))

        def risk(x):
            # Each read gets weights estimated on the disjoint pair, per band.
            error = ((x - g) / scale).square().mean(2, keepdim=True)
            local = F.avg_pool2d(error.flatten(0, 1), 13, 1, 6, count_include_pad=False)
            return local.unflatten(0, (2, 2, 2)).mean(2).flip(1).repeat_interleave(2, 1)

        a, c = risk(q), risk(d)
        confidence = (c - a) / (a + c + 1e-4)
        # Abstain on close calls. The supervised clean loss always remains active.
        mentor = torch.where(confidence > 0, q, d)
        weight = confidence.abs()
    loss = weight * ((y - mentor) / scale).square()
    return torch.log1p(loss[..., 8:-8, 8:-8].mean((1, 2, 3, 4))).mean()


def phase_risk(z, b):
    """Match the two-read mean change along the clean template and its spatial derivatives."""
    if b["domain"] != "strand" or not b.get("paired_detail") or len(z) != 4:
        raise ValueError("Need coupled A0,A1,B0,B1 states")
    target = signed_gat(b["target"], b["shot"], b["read"])
    scale = 0.006 + 0.5 * b["shot"][:1, None, None, None].sqrt()
    reference = target[:1] - target[2:3]
    change = ((z[:2] - z[2:]).mean(0, keepdim=True) - reference) / scale
    template = reference / scale
    # Local inner products with the high-pass template detect contrast errors.
    # The two tangent-of-translation templates detect quadrature/phase errors.
    band = template - lowpass(template)
    dy, dx = torch.gradient(band, dim=(-2, -1))
    basis = torch.cat((band, dy, dx), 1)
    err = (change - lowpass(change)).repeat(1, 3, 1, 1)

    def pool(x):
        return F.avg_pool2d(x[..., 8:-8, 8:-8], 16, 8)

    energy = pool(basis.square())
    power = energy + 0.01
    aligned = pool(err * basis) / power
    support = energy / power
    response = (support * aligned.square()).sum() / support.sum().clamp_min(1)
    # Independently penalize variation in quiet, unchanged pixels. The existing
    # signed-response and ring losses still supervise gaps and distant leakage.
    blank = 1 - F.max_pool2d((template.abs().amax(1, keepdim=True) > 1e-5).float(), 7, 1, 3)
    texture = (target - lowpass(target)) / scale
    quiet = blank / (1 + 16 * lowpass(texture.square()))
    noise = (z[::2] - z[1::2]) / scale
    jitter = (noise.square() * quiet[::2])[..., 8:-8, 8:-8].mean()
    return torch.log1p(response) + 0.1 * torch.log1p(jitter)


class TrainingE4M3(nn.Conv2d):
    """Straight-through E4M3 at just the operands exported with Q/DQ."""

    def forward(self, x):
        a = scaled_e4m3(x, self.input_peak)
        w = scaled_e4m3(self.weight, self.weight.detach().abs().amax())
        return self._conv_forward(a, w, self.bias)


def install_quantization(model, peaks):
    from probe_nafnet_e4m3 import deep_layers

    layers = deep_layers(model)
    if len(layers) != 88 or layers.keys() != peaks.keys():
        raise ValueError("Expected full-depth pointwise calibration")
    for key, layer in layers.items():
        if not 0 < peaks[key] < 65504 or layer.kernel_size != (1, 1):
            raise ValueError("Invalid E4M3 layer or calibration range")
        # Retain parameter names for EMA, optimizer resume and standard FP16 export.
        layer.__class__ = TrainingE4M3
        layer.register_buffer("input_peak", torch.tensor(peaks[key]), persistent=False)
