"""Independent Bayer cross-spectra and their local spatial support at native resolution."""

import math

import torch
from torch.nn import functional as F

from .cfa import unpack


def spectral_bands(z, colors, clipped, noise, width, color_gate="two-sided"):
    """Phase-align four windowed Bayer spectra, then resynthesize three supported bands."""
    b, _, h, w = z.shape
    hop = width // 2
    pad = (hop, hop + (-w) % hop, hop, hop + (-h) % hop)
    ph, pw = h + pad[2] + pad[3], w + pad[0] + pad[1]
    phase = torch.arange(4, device=z.device)
    green = torch.where(colors == 1, phase, 4).sort(1).values[:, :2]
    order = torch.stack((colors.argmin(1), green[:, 0], green[:, 1], colors.argmax(1)), 1)
    index = order[:, :, None, None].expand_as(z)

    def patches(t):
        return F.pad(t, pad).unfold(2, width, hop).unfold(3, width, hop)

    window = torch.hann_window(width, device=z.device)
    window = window[:, None] * window[None]
    sites = patches(z.gather(1, index))
    weight = patches((~clipped.gather(1, index)).float()) * window
    mean = (sites * weight).sum((-1, -2), keepdim=True) / weight.sum(
        (-1, -2), keepdim=True
    ).clamp_min(1e-8)
    freq = torch.fft.rfft2((sites - mean) * weight)
    fx, fy = torch.fft.rfftfreq(width, device=z.device), torch.fft.fftfreq(width, device=z.device)
    angle = math.pi * ((phase % 2)[:, None, None] * fx + (phase // 2)[:, None, None] * fy[:, None])
    shift = torch.polar(torch.ones_like(angle), angle)
    aligned = freq * shift[order][:, :, None, None].conj()
    red, ga, gb, blue = aligned.unbind(1)
    green_mean = (ga + gb) / 2
    energy = weight.square().sum((-1, -2))
    er, ea, eb, eb2 = energy.unbind(1)
    eg = (ea + eb) / 4
    gg = (ga * gb.conj()).real
    rg, bg = ((c * green_mean.conj()).real for c in (red, blue))
    threshold = 0.5 * math.log(width**2)
    if color_gate == "two-sided":
        rg, bg = rg.abs(), bg.abs()
    elif color_gate == "green-consensus":
        # Each signed hypothesis needs corroboration from both green phases.
        # The two products share a color sample; they are not independent tests.
        def corroborated(color):
            a, b = (color * ga.conj()).real, (color * gb.conj()).real
            return torch.maximum(torch.minimum(a, b), torch.minimum(-a, -b))

        rg, bg = corroborated(red), corroborated(blue)
    elif color_gate != "positive":
        raise ValueError(f"Unknown color cross-spectrum gate {color_gate!r}")
    signal = torch.stack((rg, gg, bg), 1)
    scale = torch.stack((er * eg, ea * eb, eb2 * eg), 1).sqrt()[..., None, None]
    power = noise.reshape(-1, 1, 1, 1, 1, 1).square() * scale
    if color_gate == "green-consensus":
        # For circular complex Gaussian noise the real cross-product has Laplace
        # scale power/2. Pay for both signs on R/B, leaving the green test unchanged.
        adjustment = power.new_tensor([1, 0, 1]).view(1, 3, 1, 1, 1, 1)
        threshold = threshold + 0.5 * math.log(2) * adjustment
    signal = (signal - threshold * power).clamp_min(0)
    gain = signal / (signal + power + 1e-12)
    combined = torch.stack((red, green_mean, blue), 1) * gain
    windows = torch.fft.irfft2(
        combined[:, :, None] * shift[None, None, :, None, None], s=(width, width)
    )
    gh, gw = windows.shape[3:5]

    def overlap(v):
        blocks = v.flatten(-2).flatten(-3, -2).transpose(-1, -2).reshape(b, -1, gh * gw)
        total = F.fold(blocks, (ph, pw), width, stride=hop)
        return total[..., hop : hop + h, hop : hop + w]

    divisor = overlap(window.square().expand(b, 1, gh, gw, width, width)).clamp_min(1e-8)
    return F.pixel_shuffle(overlap(windows * window) / divisor, 2)


def measurement_features(z, colors, clipped, noise, color_gate="two-sided"):
    with torch.autocast(z.device.type, enabled=False):
        short, long = (
            spectral_bands(z.float(), colors, clipped, noise, width, color_gate)
            for width in (16, 64)
        )
        masks = F.one_hot(colors, 3).permute(0, 2, 1)[:, :, :, None, None]
        native = unpack(z)
        mask = F.pixel_shuffle((masks * (~clipped[:, None])).flatten(1, 2).float(), 2)

        def avg(x):
            return F.avg_pool2d(x, 9, 1, 4, count_include_pad=False)

        centered = (native - avg(native * mask) / avg(mask).clamp_min(0.01)) * mask
        dot = avg(long * centered)
        norm = (avg(long.square() * mask) * avg(centered.square()) + 1e-14).sqrt()
        support = (dot / norm).clamp(-1, 1)
        unit = 0.018 + 3 * noise
        return torch.cat((torch.asinh(short / unit), torch.asinh(long / unit), support), 1)
