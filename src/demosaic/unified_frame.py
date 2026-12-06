"""Single-pass signed-GAT restoration with a phase-shared stem and sensor-frame optics."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .bayer_geometry import rectified_phases
from .cfa import malvar, unpack
from .frame_geometry import coordinates, fit_radial, radial_field
from .pretrained_rgb import RgbRestorationTrunk
from .unified_gat import LensEncoder, signed_gat


class WindowAttention(nn.Module):
    """Content-dependent non-local averaging with overlapping keys at 1/8 resolution."""

    def __init__(self, channels=512, width=64, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Conv2d(channels, 3 * width, 1, bias=False)
        self.project = nn.Conv2d(width, channels, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.full((heads, 1, 1), math.log(8)))
        nn.init.zeros_(self.project.weight)

    def forward(self, features):
        b, _, h, w = features.shape
        window, halo = 8, 2
        pad = (0, -w % window, 0, -h % window)
        padded = F.pad(features, pad, mode="replicate") if any(pad) else features
        q, k, v = self.qkv(padded).chunk(3, 1)
        hp, wp = q.shape[-2:]
        d = q.shape[1] // self.heads

        def partition(t, border):
            size = window + 2 * border
            if border:
                t = F.pad(t, (border,) * 4, mode="replicate")
            patches = F.unfold(t, kernel_size=size, stride=window)
            return patches.reshape(b, self.heads, d, size * size, -1).permute(0, 4, 1, 3, 2)

        query, key, value = partition(q, 0), partition(k, halo), partition(v, halo)
        query = F.normalize(query.float(), dim=-1, eps=1e-5).to(q.dtype)
        key = F.normalize(key.float(), dim=-1, eps=1e-5).to(k.dtype)
        logits = (query @ key.transpose(-1, -2)) * self.log_temperature.exp().clamp(max=32)
        # A uniform neighborhood contributes no contrast. The ordinary DRUNet skip carries its DC.
        mix = logits.softmax(-1).to(v.dtype) @ (value - value.mean(-2, keepdim=True))
        mixed = mix.permute(0, 2, 4, 3, 1).reshape(b, -1, (hp // window) * (wp // window))
        mixed = F.fold(mixed, (hp, wp), kernel_size=window, stride=window)
        return features + self.project(mixed[..., :h, :w]).to(features.dtype)


class FrameUnifiedGAT(nn.Module):
    read_likelihood = None

    def __init__(self, bottleneck="attention"):
        super().__init__()
        self.backbone = RgbRestorationTrunk(hidden_autocast=True, middle_skip_fp32=True)
        self.spectrum = None
        if bottleneck == "attention":
            self.backbone.m_body.add_module("nonlocal", WindowAttention())
        elif bottleneck == "green-spectrum":
            from .green_spectrum import GreenSpectrum

            self.spectrum = GreenSpectrum()
        else:
            raise ValueError(f"Unknown sensor-frame bottleneck {bottleneck!r}")
        self.lens = LensEncoder(measured_flow=True)
        self.stem = nn.Conv2d(21, 32, 3, padding=1)
        self.metadata = nn.Linear(16, 32)
        self.condition = nn.Conv2d(32, 64, 1, bias=False)
        nn.init.zeros_(self.condition.weight)
        self.shot, self.read = 0.0, 0.0
        self.optical_sigma = None
        self.saturation_cutoff = 1 - 0.5 / 65535
        self.sensor_frame_geometry = True
        self.project_noiseless = False

    def set_noise(self, shot, read):
        self.shot, self.read = shot, read

    @staticmethod
    def noise_scale(shot, read):
        base = read + 0.375 * shot.square()
        return torch.where(shot > 0, ((shot + base).sqrt() + base.sqrt()) / 2, read.sqrt())

    @staticmethod
    def evidence(z, noise, colors):
        green = (z * (colors == 1)[:, :, None, None]).sum(1, keepdim=True) / 2
        variation = F.avg_pool2d(
            (green - F.avg_pool2d(green, 5, 1, 2, count_include_pad=False)).square(),
            7,
            1,
            3,
            count_include_pad=False,
        )
        return variation / (variation + 2 * noise.square() + 0.00002)

    def calibration_weight(self, packed, z, noise, colors, cutoff):
        clipped = (packed >= cutoff).float().mean(1, keepdim=True)
        visible = (1 - F.avg_pool2d(clipped, 7, 1, 3, count_include_pad=False)).square()
        return visible * self.evidence(z, noise, colors)

    def calibration_samples(self, packed, colors):
        measured = (
            self.read_likelihood.marginalize(packed, self.read) if self.read_likelihood else packed
        )
        z = signed_gat(measured, self.shot, self.read)
        shot, read = [
            torch.as_tensor(v, device=z.device).reshape(-1, 1, 1, 1) for v in (self.shot, self.read)
        ]
        noise = self.noise_scale(shot, read)
        b, _, h, w = z.shape
        empty = z.new_zeros(b, 4, 2 * h, 2 * w)
        cutoff = torch.as_tensor(self.saturation_cutoff, device=z.device).reshape(1, -1, 1, 1)
        evidence = self.calibration_weight(packed, z, noise, colors, cutoff)
        options = {"evidence": evidence} if hasattr(self.lens, "presence") else {}
        field, _ = self.lens(z, colors, empty, z.new_zeros(b, 1, 1, 1), noise, **options)
        return field, evidence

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
        blur_sigma=None,
        sensor_frame=None,
        shared_frame=False,
        frame_coefficients=None,
        saturation_cutoff=None,
        return_aux=False,
        return_gat=False,
        return_band_terms=False,
    ):
        b, _, h, w = packed.shape
        H, W = 2 * h, 2 * w
        colors = colors.reshape(-1, 4).expand(b, -1)

        def scalar(x):
            return (
                torch.as_tensor(x, dtype=torch.float32, device=packed.device)
                .reshape(-1, 1, 1, 1)
                .expand(b, -1, -1, -1)
            )

        shot, read = scalar(self.shot), scalar(self.read)
        observed = packed
        if self.read_likelihood:
            packed = self.read_likelihood.marginalize(observed, read)
        z = signed_gat(packed, shot, read)
        noise = self.noise_scale(shot, read)
        available = scalar(
            float(lens_offsets is not None) if prior_present is None else prior_present
        )
        supplied = z.new_zeros(b, 4, H, W) if lens_offsets is None else lens_offsets.float()
        xy = (
            coordinates(sensor_frame, H, W) if sensor_frame is not None else z.new_zeros(b, 2, H, W)
        )
        cutoff = self.saturation_cutoff if saturation_cutoff is None else saturation_cutoff
        cutoff = torch.as_tensor(cutoff, device=z.device, dtype=z.dtype)
        if cutoff.ndim == 1:
            cutoff = cutoff.reshape(1, 4, 1, 1)
        observed_cutoff = cutoff
        if self.read_likelihood:
            # Carry the original detector's saturation decision through the input change.
            cutoff = cutoff + (packed - observed)
        if frame_coefficients is not None:
            flow = radial_field(frame_coefficients, xy)
            _, inferred = self.lens(z, colors, flow, torch.ones_like(available), noise)
        elif prior_present is None and lens_offsets is not None:
            flow, inferred = self.lens(z, colors, supplied, available, noise)
        else:
            evidence = self.calibration_weight(packed, z, noise, colors, cutoff)
            options = {"evidence": evidence} if hasattr(self.lens, "presence") else {}
            local, inferred = self.lens(z, colors, supplied, available, noise, **options)
            if sensor_frame is None:
                ev = F.interpolate(evidence, size=(H, W), mode="nearest")
                blind = (local * ev).sum((-1, -2), keepdim=True) / ev.sum(
                    (-1, -2), keepdim=True
                ).clamp_min(1)
            else:
                blind = radial_field(
                    fit_radial(
                        local,
                        xy,
                        evidence,
                        whole_frame=shared_frame,
                        regularize_by_evidence=getattr(self, "evidence_weighted_ridge", False),
                    ),
                    xy,
                )
            flow = torch.lerp(blind, local, available)
        sigma = self.optical_sigma if blur_sigma is None else blur_sigma
        if sigma is None:
            blur, known = inferred, torch.zeros_like(available)
        else:
            sigma = torch.as_tensor(sigma, dtype=torch.float32, device=z.device).reshape(
                -1, 3, 1, 1
            )
            known = (sigma >= 0).all(1, keepdim=True).float().expand_as(available)
            blur = torch.where(known.bool(), sigma, inferred)
        wbs = z.new_ones(b, 3) if wb is None else wb.reshape(-1, 3).expand(b, -1)
        identity = torch.eye(3, device=z.device).reshape(1, 9)
        matrix_delta = (
            z.new_zeros(b, 9)
            if matrix is None
            else (matrix.reshape(-1, 9) - identity).expand(b, -1)
        )
        measured_band = None
        spectral_cues = None
        coordinates_model = getattr(self, "spectral_coordinates", None)
        grid = None
        interpolation = getattr(self, "guided_rectification", None)
        if interpolation:
            from .sensor_optics import DetectorGrid, guided_phase_rectification

            grid = DetectorGrid(packed, colors, flow)
        if coordinates_model is not None:
            packed, z, cutoff, measured_band, spectral_cues = coordinates_model(
                packed,
                colors,
                flow,
                cutoff,
                shot,
                read,
                noise,
                **(
                    {"grid": grid} if grid is not None and coordinates_model.green_reference else {}
                ),
            )
        with torch.autocast(z.device.type, enabled=False):
            aligned = (
                guided_phase_rectification(
                    z,
                    colors,
                    flow,
                    noise,
                    grid,
                    clipped=(packed >= cutoff)
                    if interpolation == "signed-green-censored"
                    else None,
                )
                if grid is not None
                else rectified_phases(z, colors, flow)
            )
            balance = torch.where((shot == 0).reshape(b, 1), wbs, torch.ones_like(wbs))
            anchor = malvar(aligned, colors, balance)
            if getattr(self, "noise_anchor", None) is not None:
                anchor = self.noise_anchor(anchor, noise)
            # A change elsewhere in the exposure cannot change the GAT coordinate system.
            span = 0.32 + 8 * noise
            masks = (
                F.one_hot(colors, 3).permute(0, 2, 1)[:, :, :, None, None].expand(-1, -1, -1, h, w)
            )
            masks = unpack(masks.reshape(b * 3, 4, h, w).float()).reshape(b, 3, H, W)
            sites = torch.cat(
                (
                    unpack(z) / span * masks,
                    unpack(aligned) / span * masks,
                    masks,
                    unpack((packed >= cutoff).float()) * masks,
                    flow / 4,
                    blur.expand(-1, -1, H, W) / 2,
                    xy,
                ),
                1,
            )
            metadata = torch.cat(
                (
                    wbs.clamp_min(1e-6).log2(),
                    matrix_delta,
                    (shot.sqrt() * 15).flatten(1),
                    (read.sqrt() * 140).flatten(1),
                    available.flatten(1),
                    known.flatten(1),
                ),
                1,
            )
        inputs = (
            sites,
            metadata,
            anchor,
            span,
            noise,
            packed,
            z,
            colors,
            flow,
            blur,
            cutoff,
            shot,
            read,
        )
        conditioning = {} if spectral_cues is None else {"spectral_cues": spectral_cues}
        support_gain = getattr(self, "psf_support_gain", None)
        native_strength = getattr(self, "native_psf_strength", None) if sigma is not None else None
        output_kernel = getattr(getattr(self, "backbone", None), "optical_output", None) if sigma is not None else None
        decoder_optics = sigma is not None and hasattr(getattr(self, "backbone", None), "optical_decoder")
        measured_output = decoder_optics or (output_kernel is not None and output_kernel.mode == "measured")
        support = None
        if support_gain is not None or native_strength is not None or measured_output:
            from .optical_conditioning import measured_psf_support, visible_psf_gain

            support = measured_psf_support(observed, shot, read)
            if support_gain is not None:
                conditioning["psf_support"] = support * support_gain
            if native_strength is not None:
                conditioning["native_psf_gain"] = visible_psf_gain(
                    observed, observed_cutoff, shot, read, blur * known, support, native_strength
                )
        if output_kernel is not None or decoder_optics:
            from .optical_output import output_factor

            conditioning["output_psf"] = output_factor(
                sigma.clamp_min(0), (sigma >= 0).all(1, keepdim=True),
                support=support if measured_output else None,
                raw=observed, cutoff=observed_cutoff, shot=shot, read=read,
            )
        result = self.restore_sensor(*inputs, **conditioning)
        band_terms = None
        if return_band_terms and not (return_aux and getattr(coordinates_model, "orientation_output", False)):
            raise ValueError("Material partition supervision requires auxiliary directional outputs")
        if getattr(coordinates_model, "orientation_output", False):
            restored, latent, gain = result
            if return_band_terms:
                band_terms = {"unit_band": measured_band.detach().sum(1)}
            measured_band = (gain.unsqueeze(2) * measured_band).sum(1)
        else:
            restored, latent = result
        if getattr(self, "project_noiseless", False):
            # Ordinary RAW inference supplies scalar camera noise. Avoid both a
            # host/GPU synchronization and an optical forward pass in that case.
            scalar_profile = isinstance(self.shot, (int, float)) and isinstance(
                self.read, (int, float)
            )
            if not scalar_profile or self.shot == self.read == 0:
                from .noiseless_optics import noiseless_projection

                restored = noiseless_projection(
                    restored, packed, colors, wbs, flow, blur, cutoff, shot, read
                )
        if measured_band is None:
            result = restored if return_gat else signed_gat(restored, shot, read, inverse=True)
        else:
            base = signed_gat(restored, shot, read, inverse=True)
            linear = base + measured_band
            if band_terms is not None:
                band_terms.update(base_radiance=base, measured_band=measured_band)
            result = signed_gat(linear, shot, read) if return_gat else linear
        if return_aux:
            aux = dict(field=flow, blur=inferred, anchor=anchor, span=span)
            if band_terms is not None:
                aux.update(band_terms)
            if latent is not None:
                aux["latent"] = latent
            return result, aux
        return result

    def restore_sensor(
        self,
        sites,
        metadata,
        anchor,
        span,
        noise,
        packed,
        z,
        colors,
        flow,
        blur,
        cutoff,
        shot,
        read,
    ):
        b, _, H, W = anchor.shape
        feature = self.condition(
            F.silu(self.stem(sites) + self.metadata(metadata)[:, :, None, None])
        )
        pad = (0, -W % 8, 0, -H % 8)

        def padded(x):
            return F.pad(x, pad, mode="replicate") if any(pad) else x

        residual = self.backbone(
            padded(anchor / span),
            padded((noise / span).expand(b, 1, H, W)),
            head_offset=padded(feature),
            middle_offset=(
                self.spectrum(z, colors, noise, packed >= cutoff)
                if self.spectrum is not None
                else None
            ),
        )
        restored = anchor + span * residual[..., :H, :W]
        return restored, None
