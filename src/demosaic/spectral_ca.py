"""Calibrated Bayer reconstruction with a phase-coherent signal path and a residual denoiser."""

import torch
from torch import nn
from torch.nn import functional as F

from .cfa import mosaic


def local_mean(image, width):
    radius = width // 2
    horizontal = F.avg_pool2d(F.pad(image, (radius, radius, 0, 0), mode="replicate"), (1, width), 1)
    return F.avg_pool2d(F.pad(horizontal, (0, 0, radius, radius), mode="replicate"), (width, 1), 1)


def confirmed_amplitude(packed, component, colors, shot, read, difference, gids, support=None):
    """Validate the local modulation with the complementary CFA phase at its actual site."""
    proposal = mosaic(component, colors)
    opposite = torch.where(torch.arange(4, device=colors.device)[None] == gids[:, :1], -1.0, 1.0)
    independent = proposal + opposite[:, :, None, None] * (colors == 1)[
        :, :, None, None
    ] * F.pixel_unshuffle(difference, 2)
    template = independent - local_mean(independent, 7)
    measured = packed - local_mean(packed, 7)
    variance = shot * local_mean(packed, 9).clamp_min(0) + read + 1e-9
    xy = (template * measured / variance).sum(1, keepdim=True)
    xx = (template.square() / variance).sum(1, keepdim=True)

    def fit(width):
        energy = (local_mean(xx, width) * width**2).clamp_min(0.01)
        cross = local_mean(xy, width) * width**2
        return ((cross + 0.5) / (energy + 1)).clamp(0, 2.8), energy, cross / (energy + 0.5).sqrt()

    wide, _, zw = fit(37)
    local, energy, zl = fit(13)
    # At low SNR borrow support along the wire unless the local evidence
    # significantly disagrees with the wider estimate, e.g. at an occlusion.
    disagreement = (wide - local).abs() * energy.sqrt()
    trust = ((disagreement - 1.25) * 2).sigmoid()
    gain = torch.lerp(
        wide * ((zw - 1.6) * 1.5).sigmoid(), local * ((zl - 0.8) * 1.5).sigmoid(), trust
    )
    if support is not None:
        gain = gain * support(template, measured, variance, colors)
    return F.interpolate(gain, scale_factor=2, mode="bilinear", align_corners=False)


def rectified_phases(packed, colors, offsets):
    """Resample each phase on its own lattice using the full sensor displacement field."""
    if offsets is None:
        return packed
    b, _, h, w = packed.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=packed.device), torch.arange(w, device=packed.device), indexing="ij"
    )
    phase = torch.arange(4, device=packed.device)
    red_x, red_y, blue_x, blue_y = offsets.unbind(1)

    def phase_field(red, blue):
        r, b = [F.pixel_unshuffle(a[:, None], 2) for a in (red, blue)]
        return r * (colors == 0)[:, :, None, None] + b * (colors == 2)[:, :, None, None]

    dx, dy = phase_field(red_x, blue_x), phase_field(red_y, blue_y)
    grid = torch.stack(((2 * xx + 1 + dx) / w - 1, (2 * yy + 1 + dy) / h - 1), -1)
    value = F.grid_sample(
        packed.reshape(b * 4, 1, h, w),
        grid.reshape(b * 4, h, w, 2),
        mode="bicubic",
        padding_mode="border",
        align_corners=False,
    )
    return torch.where(colors[:, phase, None, None] == 1, packed, value.reshape_as(packed))


def isolated_carriers(cross, variance, n, fx, fy):
    # Edges produce radial ridges in the Fourier plane. A repeating wire produces
    # an isolated peak above both the lower and the higher radial neighbours.
    z = (cross / variance[..., None, None]).clamp_min(0)
    z = torch.fft.fftshift(z, dim=-2)
    h, w = z.shape[-2:]
    view = z.reshape(-1, 1, h, w)
    pooled = F.avg_pool2d(view, 3, 1, 1)
    ky = torch.fft.fftshift(fy, dim=0) * n
    kx = fx * n
    r = (kx.square() + ky.square()).sqrt().clamp_min(1)

    def neighbor(d):
        xx = (kx + kx / r * d).expand(h, w)
        yy = (ky + ky / r * d + n // 2).expand(h, w)
        grid = torch.stack((2 * xx / (w - 1) - 1, 2 * yy / (h - 1) - 1), -1)
        return F.grid_sample(
            pooled,
            grid[None].expand(len(view), -1, -1, -1),
            align_corners=True,
            padding_mode="border",
        )

    near = torch.maximum(neighbor(-5), neighbor(5))
    ratio = pooled / (near + 0.7)
    # Spatial support in reciprocal space is based solely on sensor samples.
    seed = ((ratio - 2.5) / 2).clamp(0, 1) * ((pooled - 1.3) / 2.5).clamp(0, 1)
    seed = seed * ((r - 5) / 4).clamp(0, 1)
    spread = F.max_pool2d(seed, 5, 1, 2)
    return torch.fft.ifftshift(spread.reshape_as(z), dim=-2)


def harmonic_support(mask, cross, variance, band, fx, fy):
    """Admit a second harmonic only with an isolated fundamental and local measured cross-power."""
    h, w = mask.shape[-2:]
    shifted = torch.fft.fftshift(mask, dim=-2).reshape(-1, 1, h, w)
    half_frequency_grid = torch.stack(
        (
            fx.expand(h, w) * h / (w - 1) - 1,
            (torch.fft.fftshift(fy, dim=0).expand(h, w) * h + 2 * (h // 2)) / (h - 1) - 1,
        ),
        -1,
    )
    fundamental = F.grid_sample(
        shifted, half_frequency_grid[None].expand(len(shifted), -1, -1, -1), align_corners=True
    )
    fundamental = torch.fft.ifftshift(fundamental.reshape_as(mask), dim=-2)
    snr = cross / variance[..., None, None]
    local_snr = F.avg_pool2d(snr.reshape(-1, 1, h, w), 3, 1, 1).reshape_as(mask)
    evidence = ((local_snr - 0.55) / 2).clamp(0, 1)
    # The packed lattice supports some frequencies outside the original inscribed circle.
    # Taper at the square Nyquist boundary where the two green phases can alias.
    support = ((0.5 - torch.maximum(fx.abs(), fy.abs())) * 35).clamp(0, 1)
    return torch.maximum(mask * band, fundamental * evidence * support)


def phase_bias_rgb(correction, colors):
    """Combine four color-dependent Bayer corrections, averaging the green estimates."""
    order = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(correction)
    ordered = correction.gather(1, order)
    return torch.cat((ordered[:, :1], ordered[:, 1:3].mean(1, keepdim=True), ordered[:, 3:]), 1)


def reconcile_radiance(prediction, aligned, packed, colors, shot, read):
    """Estimate broad per-color bias from unsaturated observations with variance-based shrinkage."""
    measured = mosaic(prediction.float(), colors)
    valid = (packed < 0.985).float()
    width = max(1, min(65, *(side // 2 * 2 - 1 for side in packed.shape[-2:])))
    support = local_mean(valid, width)
    discrepancy = local_mean((aligned - measured) * valid, width) / support.clamp_min(0.001)
    mean = local_mean(packed.clamp_min(0), width)
    variance = (shot * mean + read + 1.0e-9) / (support * width**2).clamp_min(1)
    gain = discrepancy.square() / (discrepancy.square() + 2 * variance + 1.0e-12)
    correction = discrepancy * gain * support
    correction = phase_bias_rgb(correction, colors)
    return prediction + F.interpolate(
        correction, scale_factor=2, mode="bilinear", align_corners=False
    )


def reconcile_measured_color(prediction, aligned, packed, colors, shot, read, *, valid_sites=None):
    """Fit low-frequency color bias using the actual count of unsaturated detector samples."""
    modeled = mosaic(prediction.float(), colors)
    width = max(1, min(65, *(side // 2 * 2 - 1 for side in packed.shape[-2:])))
    radius = width // 2

    def box(values):
        # Zero padding gives cropped windows at real/tile boundaries. Normalizing
        # by the valid count below gives each distinct photosite one vote.
        horizontal = F.avg_pool2d(values, (1, width), 1, (0, radius))
        return F.avg_pool2d(horizontal, (width, 1), 1, (radius, 0))

    sample_variance = shot * modeled.clamp_min(0) + read + 1.0e-10
    # Near saturation, selecting a site by its noisy ADC value alone favors
    # negative fluctuations. Predict a three-sigma margin from the reconstruction.
    valid_sites = packed < 0.985 if valid_sites is None else valid_sites
    valid = (valid_sites & (modeled + 3 * sample_variance.sqrt() < 0.985)).float()
    support = box(valid)
    discrepancy = box((aligned - modeled) * valid) / support.clamp_min(1.0e-6)
    variance = box(sample_variance * valid) / (width**2 * support.square()).clamp_min(1.0e-7)
    gain = discrepancy.square() / (discrepancy.square() + 2 * variance + 1.0e-12)
    correction = discrepancy * gain * (4 * support).clamp(max=1)
    rgb = phase_bias_rgb(correction, colors)
    return prediction + F.interpolate(
        rgb, size=prediction.shape[-2:], mode="bilinear", align_corners=False
    )


class SpectralMeasurements(nn.Module):
    """Estimate locally repeating irradiance using cross-power of independent green phases."""

    def __init__(self, confirm=True, harmonics=False):
        super().__init__()
        self.confirm = confirm
        self.harmonics = harmonics
        self.support = None
        self.condition_optics = False
        self.finite_aperture = False
        self.directional_support = False
        self.parameters_raw = nn.Parameter(torch.zeros(3))
        self.optical = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 4, 3, padding=1),
        )
        nn.init.zeros_(self.optical[-1].weight)
        nn.init.zeros_(self.optical[-1].bias)

    def separate(self, packed, colors, shot, read):
        b, _, h, w = packed.shape
        # The window length sets frequency resolution. All orientations and pitches
        # between the local trend and the packed sampling limit are eligible.
        n = min(192 if self.confirm else 96, h, w)
        n = max(4, n // 4 * 4)
        step = n // 2
        pad = (step, step + (-w) % step, step, step + (-h) % step)
        z = torch.arange(n, device=packed.device, dtype=packed.dtype)
        win1 = (torch.pi * (z + 0.5) / n).sin().square()
        win = win1[:, None] * win1
        padded = F.pad(packed, pad, mode="replicate")

        def patches(im):
            return im.unfold(2, n, step).unfold(3, n, step).permute(0, 2, 3, 1, 4, 5)

        means = local_mean(packed, 9)
        si = (shot * means.clamp_min(0) + read + 1.0e-11).sqrt()
        # Limit broad edges and hot pixels before testing narrow peaks.
        details = (packed - means).clamp(min=-4 * si, max=4 * si)
        batch = torch.arange(b, device=packed.device)
        gids = colors.argsort(dim=1, stable=True)[:, 1:3]
        greens = details[batch[:, None], gids]
        # Outside the detector there are no independent observations. Replicating
        # the last row or column can otherwise create an artificial Fourier ridge.
        v = patches(F.pad(greens, pad, mode="constant" if self.finite_aperture else "replicate"))
        coeff = torch.fft.rfft2(v * win)
        fy = torch.fft.fftfreq(n, device=z.device)[:, None]
        fx = torch.fft.rfftfreq(n, device=z.device)[None, :]

        def ramp(phases):
            return torch.exp(
                1j
                * torch.pi
                * (fy * (phases // 2)[..., None, None] + fx * (phases % 2)[..., None, None])
            )

        coeff = coeff * ramp(gids).conj()[:, None, None]
        cross = (coeff[:, :, :, 0] * coeff[:, :, :, 1].conj()).real
        spec = coeff.mean(3)
        patch_mean = patches(padded).mean((-1, -2))
        green_mean = patch_mean.gather(
            -1, gids[:, None, None].expand(-1, *patch_mean.shape[1:3], -1)
        ).mean(-1)
        variance = (
            green_mean.clamp_min(0) * shot.view(-1, 1, 1) + read.view(-1, 1, 1) + 1.0e-11
        ) * win.square().sum()
        p = self.parameters_raw.sigmoid()
        excess = cross / variance[..., None, None] - (1.2 + 3.0 * p[0])
        mask = (excess / (excess.clamp_min(0) + 1 + 2 * p[1])).clamp(0, 1)
        if self.confirm:
            mask = isolated_carriers(cross, variance, n, fx, fy)
        radius2 = fx.square() + fy.square()
        band = ((radius2.sqrt() - 2 / n) * n / 2).clamp(0, 1) * (
            (0.49 - radius2.sqrt()) * 15
        ).clamp(0, 1)
        if self.harmonics:
            mask = harmonic_support(mask, cross, variance, band, fx, fy)
            band = torch.ones_like(band)
        # The coherent component is most useful when noise obscures local detail.
        snr = green_mean.clamp_min(0) / (variance / win.square().sum()).sqrt()
        noisy_weight = (12 / (snr + 1)).clamp(max=1)
        spec = spec * mask * band * noisy_weight[..., None, None]
        phase = torch.arange(4, device=z.device)

        def synthesize(spectrum):
            tiles = torch.fft.irfft2(spectrum[:, :, :, None] * ramp(phase), s=(n, n)) * win
            columns = tiles.permute(0, 3, 4, 5, 1, 2).reshape(b, 4 * n * n, -1)
            size = padded.shape[-2:]
            out = F.fold(columns, size, n, stride=step)
            weight = F.fold(
                win.square().reshape(1, n * n, 1).expand(1, -1, columns.shape[-1]),
                size,
                n,
                stride=step,
            )
            out = (out / weight.clamp_min(1.0e-7))[:, :, step : step + h, step : step + w]
            return F.pixel_shuffle(out, 2)

        # Invert part of the optical attenuation on supported frequencies.
        gain = 1 + (0.12 + 2.5 * p[2]) * ((2 * torch.pi) ** 2 * radius2 / 8).clamp(max=1.3)
        mtf_inverse = torch.exp((2 * torch.pi**2 * 0.85**2 / 4) * radius2).clamp(max=1.8)
        local = local_mean(packed, 17)
        ordered = local.gather(
            1, colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(local)
        )
        g = ordered[:, 1:3].mean(1, keepdim=True)
        chroma = torch.cat((ordered[:, :1], g, ordered[:, 3:]), 1)
        ratios = ((chroma + 0.0008) / (g.clamp_min(0) + 0.0008)).clamp(0.1, 4)
        ratios = F.interpolate(ratios, size=(2 * h, 2 * w), mode="bilinear", align_corners=False)
        if not self.confirm:
            return synthesize(spec) * ratios, synthesize(spec * gain) * ratios
        difference_spec = (
            0.5
            * (coeff[:, :, :, 0] - coeff[:, :, :, 1])
            * mask
            * band
            * noisy_weight[..., None, None]
        )
        # A narrow spectral peak elsewhere in the window is not evidence that
        # the oscillation continues across a rail, border or texture transition.
        # Test local low-frequency departures against the noise of 5x5 phase means.
        mean_green = packed.gather(1, gids[:, :, None, None].expand(-1, -1, h, w)).mean(
            1, keepdim=True
        )
        low = local_mean(mean_green, 5)
        departure = (low - local_mean(low, 19)).square()
        floor = (shot * low.clamp_min(0) + read + 1.0e-10) / 50
        edge_energy = local_mean(departure / (floor + 1.0e-10), 9)
        safe_edge = (1 + ((edge_energy - 1.5).clamp_min(0) / 5).square()).reciprocal()
        safe_edge = F.interpolate(safe_edge, scale_factor=2, mode="bilinear", align_corners=False)

        def recover(carrier, discrepancy):
            direction = synthesize(carrier) * ratios
            sharp = synthesize(carrier * gain * mtf_inverse) * ratios
            weight = (
                confirmed_amplitude(
                    packed,
                    direction,
                    colors,
                    shot,
                    read,
                    synthesize(discrepancy),
                    gids,
                    self.support,
                )
                * safe_edge
            )
            return direction * weight, sharp * weight

        if not self.directional_support:
            return recover(spec, difference_spec)
        # Confirm each orientation independently. A continuing set of wires
        # supplies no evidence that a crossing set continues into an occluder.
        angle = torch.atan2(fy, fx).remainder(torch.pi)
        sectors = (angle * (3 / torch.pi) + 0.5).floor().long() % 3
        terms = [recover(spec * (sectors == j), difference_spec * (sectors == j)) for j in range(3)]
        return tuple(sum(parts) for parts in zip(*terms))

    def split_aligned(self, packed, aligned, colors, offsets, shot, read):
        plain, sharp = self.separate(aligned, colors, shot, read)
        residual = aligned - mosaic(plain, colors)
        # Train an optical inverse in the measured phases. Keep original samples
        # and the local residual available before joint demosaicing and denoising.
        mean = F.avg_pool2d(F.pad(aligned, (1, 1, 1, 1), mode="replicate"), 3, 1)
        local_scale = mean.clamp_min(0) + 0.002
        var = (shot * mean.clamp_min(0) + read + 1.0e-10).sqrt()
        geometry = torch.zeros_like(packed) if offsets is None else F.avg_pool2d(offsets, 2)
        features = torch.cat(
            ((aligned - mean) / local_scale, mean.clamp_min(0).sqrt(), var / local_scale, geometry),
            1,
        )
        inverse = 0.45 * torch.tanh(self.optical(features).float()) * (aligned - mean)
        if self.condition_optics:
            inverse = inverse * displacement_weight(geometry)
        return residual + inverse, sharp

    def forward(self, packed, colors, offsets, shot, read):
        aligned = rectified_phases(packed, colors, offsets)
        return self.split_aligned(packed, aligned, colors, offsets, shot, read)


def displacement_weight(offsets):
    """Smoothly admit the calibrated inverse in proportion to lateral separation in pixels."""
    return (offsets.square().sum(dim=1, keepdim=True) / 0.25).clamp(max=1)


class SpectralCA(nn.Module):
    def __init__(self, backbone, measurements):
        super().__init__()
        self.backbone = backbone
        self.measurements = measurements
        self.config = backbone.config
        self.project_adc = False
        self.has_adc = False
        self.color_estimator = reconcile_radiance
        self.sensor_readout = None
        self.paired_views = False
        self.direct_inverse = None
        self.detail_readout = None
        self.calibrated_detail_only = False
        self.optical_readout = None
        self.optical_sigma = None
        self.calibrated_optics = False
        self.register_buffer("transfer_gain", torch.ones(()), persistent=False)

    def set_noise(self, shot, read):
        self.shot, self.read = shot, read
        if self.project_adc:
            s = torch.as_tensor(shot).detach().reshape(-1).cpu()
            r = torch.as_tensor(read).detach().reshape(-1).cpu()
            self.has_adc = bool(((s == 0) & (r == 0)).any())
        self.backbone.set_noise(shot, read)

    def set_refinement_precision(self, precision):
        self.backbone.set_refinement_precision(precision)

    def forward(self, packed, variance, colors, wb=None, matrix=None, *, lens_offsets=None):
        if colors.ndim == 1:
            colors = colors[None].expand(len(packed), -1)
        shape = (-1, 1, 1, 1)
        shot = torch.as_tensor(self.shot, device=packed.device, dtype=packed.dtype).reshape(shape)
        read = torch.as_tensor(self.read, device=packed.device, dtype=packed.dtype).reshape(shape)
        with torch.autocast(packed.device.type, enabled=False):
            aligned = rectified_phases(packed.float(), colors, lens_offsets)
            detector_grid = None
            if self.optical_readout is not None and lens_offsets is not None:
                from .sensor_optics import DetectorGrid, stable_rectification

                detector_grid = DetectorGrid(packed, colors, lens_offsets)

                white = packed.new_ones(len(packed), 3) if wb is None else wb
                aligned = stable_rectification(
                    packed.float(),
                    aligned,
                    colors,
                    lens_offsets,
                    white,
                    shot,
                    read,
                    grid=detector_grid,
                )
            residual, signal = self.measurements.split_aligned(
                packed.float(), aligned, colors, lens_offsets, shot, read
            )
        prediction = self.backbone(residual, variance, colors, wb, matrix)
        if self.paired_views:
            # Rectification and frequency estimation stay on the physical sensor
            # grid. Transpose only the residual Bayer lattice and its noise prior.
            order = [0, 2, 1, 3]
            transposed = self.backbone(
                residual[:, order].transpose(-1, -2).contiguous(),
                variance[:, order].transpose(-1, -2).contiguous(),
                colors[:, order],
                wb,
                matrix,
            ).transpose(-1, -2)
            prediction = (prediction + transposed) * 0.5
        prediction = prediction + self.transfer_gain * signal
        if self.measurements.harmonics:
            if self.calibrated_optics and self.color_estimator is reconcile_measured_color:
                from .sensor_optics import rectified_validity

                fitted = self.color_estimator(
                    prediction,
                    aligned,
                    packed,
                    colors,
                    shot,
                    read,
                    valid_sites=rectified_validity(packed, colors, lens_offsets),
                )
            else:
                fitted = self.color_estimator(prediction, aligned, packed, colors, shot, read)
            if self.measurements.condition_optics:
                weight = 0.0 if lens_offsets is None else displacement_weight(lens_offsets)
                prediction = prediction + weight * (fitted - prediction)
            else:
                prediction = fitted
        if self.sensor_readout is not None:
            prediction = self.sensor_readout(
                prediction, aligned, colors, lens_offsets, shot, read, wb
            )
        if self.detail_readout is not None and (
            lens_offsets is not None or not self.calibrated_detail_only
        ):
            from .cfa import unpack

            batch = len(packed)
            geometry = lens_offsets
            if geometry is None:
                geometry = packed.new_zeros(batch, 4, *prediction.shape[-2:])
            balance = wb if wb is not None else packed.new_ones(batch, 3)
            optical = self.direct_inverse(
                unpack(packed)[:, 0],
                geometry,
                colors,
                balance,
                shot.reshape(-1).expand(batch),
                read.reshape(-1).expand(batch),
            )
            refined = self.detail_readout(
                prediction, optical, packed, colors, lens_offsets, shot, read
            )
            prediction = (
                torch.lerp(prediction, refined, displacement_weight(geometry))
                if self.calibrated_detail_only
                else refined
            )
        if self.optical_readout is not None:
            sigma = torch.as_tensor(
                self.optical_sigma if self.optical_sigma is not None else (0.0, 0.0, 0.0),
                device=packed.device,
                dtype=torch.float32,
            ).reshape(-1, 3, 1, 1)
            prediction = self.optical_readout(
                prediction,
                packed.float(),
                colors,
                lens_offsets,
                wb,
                shot,
                read,
                sigma,
                grid=detector_grid,
            )
        if self.has_adc:
            from .cfa import adc_cfa_projection

            # The internal ADC constraint saw the residual mosaic. Enforce the
            # actual measurement after synthesis only for clean, unshifted samples.
            supported = (shot == 0) & (read == 0)
            if lens_offsets is not None:
                supported = supported & (lens_offsets == 0).all((1, 2, 3), keepdim=True)
            projected = adc_cfa_projection(prediction, packed, colors, wb)
            prediction = torch.where(supported, projected, prediction)
        return prediction


def tile_offsets(tiles, positions, shape, profile):
    """Evaluate two radial tables at absolute sensor positions directly on the device."""
    h, w = shape
    rows, columns = [
        torch.arange(2 * length, device=tiles.device, dtype=torch.float32)
        for length in tiles.shape[-2:]
    ]
    origin = torch.as_tensor(positions, device=tiles.device)
    y = rows[None, :, None] + origin[:, 0, None, None] - h / 2
    x = columns[None, None, :] + origin[:, 1, None, None] - w / 2
    radius = torch.sqrt(x.square() + y.square()) / ((h * h + w * w) ** 0.5 / 2)
    knots = tiles.new_tensor(profile.radii)
    i = torch.searchsorted(knots, radius).clamp(1, len(knots) - 1)
    t = ((radius - knots[i - 1]) / (knots[i] - knots[i - 1])).clamp(0, 1)
    maps = []
    for values in (profile.red, profile.blue):
        k = tiles.new_tensor(values)
        scale = torch.lerp(k[i - 1], k[i], t)
        maps.extend((scale * x, scale * y))
    if hasattr(profile, "residuals"):
        distances = torch.sqrt(x.square() + y.square()).clamp_min(1e-12)
        r = tiles.new_tensor(profile.knots)
        j = torch.searchsorted(r, radius).clamp(1, len(r) - 1)
        a = ((radius - r[j - 1]) / (r[j] - r[j - 1])).clamp(0, 1)
        for c, values in enumerate(profile.residuals):
            v = tiles.new_tensor(values)
            shift = torch.lerp(v[j - 1], v[j], a) / distances
            maps[2 * c] = maps[2 * c] + shift * x + profile.translations[c][0]
            maps[2 * c + 1] = maps[2 * c + 1] + shift * y + profile.translations[c][1]
    return torch.stack(maps, 1)


def build_spectral(path=None, *, confirm=True):
    from safetensors import safe_open

    from demosaic.release_models import MODES, checkpoint_path
    from demosaic.restore import load_mode

    base, _, policy = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    model = SpectralCA(
        base.requires_grad_(False), SpectralMeasurements(confirm=confirm).to(policy["device"])
    )
    if path is not None:
        with safe_open(path, framework="pt") as file:
            tensor_names = file.keys()  # safe_open exposes keys but has no iterator.
            data = {key: file.get_tensor(key) for key in tensor_names}
            estimator = (file.metadata() or {}).get("color_estimator", "replicated")
            support_kind = (file.metadata() or {}).get("support_model")
            model.paired_views = (file.metadata() or {}).get("backbone_views", "1") == "2"
            inverse_digest = (file.metadata() or {}).get("direct_inverse_sha256")
        if inverse_digest is not None:
            from .ca_direct import load_direct
            from .spectral_support import CalibratedDetailReadout

            model.direct_inverse, actual = load_direct(
                checkpoint_path("direct-ca"), policy["device"]
            )
            if actual != inverse_digest:
                raise ValueError("Calibrated inverse checkpoint mismatch")
            model.direct_inverse.requires_grad_(False)
            model.detail_readout = CalibratedDetailReadout().to(policy["device"])
            model.detail_readout.load_state_dict(
                {
                    k.removeprefix("detail_readout."): v
                    for k, v in data.items()
                    if k.startswith("detail_readout.")
                }
            )
            model.measurements.directional_support = True
        if support_kind:
            from .spectral_support import (
                BoundarySpectralSupport,
                ChromaticSpectralSupport,
                LocalSpectralSupport,
                SensorReadout,
                SpatialSpectralSupport,
            )

            classes = {
                "local-v2": LocalSpectralSupport,
                "spatial-v3": SpatialSpectralSupport,
                "chromatic-v5": ChromaticSpectralSupport,
                "boundary-v1": BoundarySpectralSupport,
            }
            if support_kind not in classes:
                raise ValueError(f"Unknown spectral support model {support_kind!r}")
            model.measurements.finite_aperture = support_kind != "local-v2"
            model.calibrated_detail_only = support_kind in ("chromatic-v5", "boundary-v1")

            model.measurements.support = classes[support_kind]().to(policy["device"])
            model.measurements.condition_optics = True
            model.sensor_readout = SensorReadout().to(policy["device"])
            model.sensor_readout.load_state_dict(
                {
                    k.removeprefix("sensor_readout."): v
                    for k, v in data.items()
                    if k.startswith("sensor_readout.")
                }
            )
        if any(k.startswith("optical_readout.") for k in data):
            from .sensor_optics import OpticalReadout

            model.optical_readout = OpticalReadout().to(policy["device"])
            model.optical_readout.load_state_dict(
                {
                    k.removeprefix("optical_readout."): v
                    for k, v in data.items()
                    if k.startswith("optical_readout.")
                }
            )
        if estimator == "measured":
            model.color_estimator = reconcile_measured_color
        elif estimator != "replicated":
            raise ValueError(f"Unknown color estimator {estimator!r}")
        decoder = {
            k.removeprefix("decoder."): v for k, v in data.items() if k.startswith("decoder.")
        }
        if decoder:
            up = model.backbone.pretrained_rgb.network.m_up1
            expected = {k for k in up.state_dict() if k.startswith(("3.", "4."))}
            if decoder.keys() != expected:
                raise ValueError("Incomplete calibrated decoder")
            up.load_state_dict(decoder, strict=False)
            model.measurements.harmonics = True
            model.project_adc = True
        if "transfer_gain" in data:
            model.transfer_gain.copy_(data["transfer_gain"])
        model.measurements.load_state_dict(
            {
                k.removeprefix("measurements."): v
                for k, v in data.items()
                if k.startswith("measurements.")
            }
        )
        model.backbone.pretrained_rgb.network.m_tail.load_state_dict(
            {"weight": data["tail.weight"]}
        )
    return model.eval(), policy
