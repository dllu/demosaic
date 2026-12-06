"""Joint restoration initialized with the trained RGB trunk and calibrated sensor projection."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .native_spectrum import measurement_features
from .precision import ieee_fp32
from .pretrained_rgb import RgbRestorationTrunk
from .unified_frame import FrameUnifiedGAT, WindowAttention
from .unified_gat import LensEncoder


class CalibratedLens(LensEncoder):
    def __init__(self):
        super().__init__(measured_flow=True)
        self.displacement_gain = nn.Parameter(torch.zeros(2))
        self.log_blur_gain = nn.Parameter(torch.tensor(-4.0))

    def forward(self, z, colors, supplied, available, noise, *, evidence=None):
        flow, blur, hidden = self._estimate(
            z, colors, supplied, available, noise, need_features=evidence is not None
        )
        base = supplied * available
        blind, correction = self.displacement_gain.tanh().unbind()
        gain = torch.lerp(blind, correction, available)
        flow, blur = base + gain * (flow - base), blur * self.log_blur_gain.sigmoid()
        if evidence is not None:
            probabilities = self.presence(hidden, flow, blur, evidence, noise)
            gate = torch.lerp(probabilities, torch.ones_like(probabilities), available)
            flow = flow * gate[:, :2].repeat_interleave(2, dim=1)
            blur = blur * gate[:, 2:]
        return flow, blur


class CameraStemGAT(FrameUnifiedGAT):
    def __init__(self):
        nn.Module.__init__(self)
        self.backbone = RgbRestorationTrunk(hidden_autocast=True, middle_skip_fp32=True)
        self.backbone.m_body.add_module("nonlocal", WindowAttention())
        self.lens = CalibratedLens()
        self.stem = nn.Conv2d(47, 64, 1)
        self.spectrum = None
        self.use_spectrum = True
        self.color_gate = "green-consensus"
        self.evidence_weighted_ridge = True
        self.shot, self.read = 0.0, 0.0
        self.saturation_cutoff = 1 - 0.5 / 65535
        self.optical_sigma = None
        self.sensor_frame_geometry = True
        self.project_noiseless = False
        self.register_buffer("radiometry", None, persistent=False)
        self.register_buffer("electron_anchors", None, persistent=False)

    def set_radiometry(self, knots):
        device = self.stem.weight.device
        table = torch.as_tensor(knots, dtype=torch.float32, device=device)
        if (
            table.ndim != 2
            or table.shape[1] != 3
            or len(table) < 2
            or not torch.isfinite(table).all()
            or not (table[1:, 0] > table[:-1, 0]).all()
            or table[0, 0] != 0
            or not (table[:, 2] > 0).all()
        ):
            raise ValueError("Invalid noise, black, span calibration")
        self.radiometry = table.contiguous()

    def photometric_coordinates(self, noise):
        n = noise.flatten()
        table = self.radiometry
        ix = torch.searchsorted(table[:, 0].contiguous(), n).clamp(1, len(table) - 1)
        low, high = table[ix - 1], table[ix]
        weight = ((n - low[:, 0]) / (high[:, 0] - low[:, 0])).clamp(0, 1)
        values = torch.lerp(low[:, 1:], high[:, 1:], weight[:, None])
        black, width = values.T[:, :, None, None, None]
        return black, torch.maximum(width, 8 * noise).clamp_min(0.001)

    def set_electron_anchors(self, profiles):
        """Bind the gain and input-referred read noise of the calibration exposures."""
        table = self.stem.weight.new_tensor(profiles, dtype=torch.float32)
        if (
            table.ndim != 2
            or table.shape[1] != 2
            or len(table) < 2
            or not torch.isfinite(table).all()
            or not (table > 0).all()
            or not (table[1:, 0] > table[:-1, 0]).all()
        ):
            raise ValueError("Expected increasing positive shot gains and positive read variances")
        shot, read = table.T
        self.electron_anchors = torch.stack((shot.log(), read.sqrt() / shot), dim=1)

    def exposure_coordinates(self, shot, read, noise):
        """Transport the calibration's signed square-root origin to this detector's read pedestal."""
        if self.electron_anchors is None:
            return self.photometric_coordinates(noise)
        gain = torch.where(shot > 0, shot, 1)
        axis, electrons = self.electron_anchors.T
        x = gain.flatten().log()
        hi = torch.searchsorted(axis.contiguous(), x).clamp(1, len(axis) - 1)
        lo = hi - 1
        mix = ((x - axis[lo]) / (axis[hi] - axis[lo])).clamp(0, 1)
        ref = torch.lerp(electrons[lo], electrons[hi], mix).reshape_as(gain)
        reference_noise = self.noise_scale(shot, torch.where(shot > 0, (shot * ref).square(), read))
        black, span = self.photometric_coordinates(reference_noise)
        # In units of stabilized noise the centered GAT has origin
        # -2 sqrt(b/a² + 3/8). The detector samples, physical inverse and
        # reported electronic noise still use the exposure's actual (a,b).
        origin = (read / gain.square() + 0.375).sqrt()
        offset = 2 * noise * (origin - (ref.square() + 0.375).sqrt())
        ratio = noise / reference_noise.clamp_min(torch.finfo(noise.dtype).tiny)
        return torch.where(shot > 0, black * ratio - offset, black), torch.where(
            shot > 0, span * ratio, span
        )

    @torch.no_grad()
    def initialize_donors(self, camera, geometry):
        rgb = {
            k.removeprefix("pretrained_rgb.network."): v
            for k, v in camera.items()
            if k.startswith("pretrained_rgb.network.")
        }
        missing, unexpected = self.backbone.load_state_dict(rgb, strict=False)
        if unexpected or set(missing) != {
            "m_body.nonlocal." + k
            for k in self.backbone.m_body.get_submodule("nonlocal").state_dict()
        }:
            raise ValueError(f"Unexpected RGB donor keys: {missing}, {unexpected}")
        lens = {k.removeprefix("lens."): v for k, v in geometry.items() if k.startswith("lens.")}
        missing, unexpected = self.lens.load_state_dict(lens, strict=False)
        if unexpected or set(missing) != {"displacement_gain", "log_blur_gain"}:
            raise ValueError("Unexpected lens donor")
        self.stem.weight.zero_()
        self.stem.weight[:, :21].copy_(camera["pretrained_rgb.measurement_adapter.weight"])
        self.stem.bias.copy_(camera["pretrained_rgb.measurement_adapter.bias"])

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
        *,
        spectral_cues=None,
        psf_support=None,
        native_psf_gain=None,
        output_psf=None,
    ):
        b, _, h, w = sites.shape
        family = torch.where(
            shot > 0,
            torch.log1p(read.sqrt() / shot.clamp_min(1e-15)) / 3,
            torch.where(read > 0, -1.0, -2.0),
        )
        identity = torch.eye(3, device=z.device).flatten()
        camera = torch.cat((metadata[:, :3], metadata[:, 3:12] + identity), 1)[:, :, None, None]
        black = torch.zeros_like(span)
        if self.radiometry is not None:
            black, width = self.exposure_coordinates(shot, read, noise)
            mask = sites[:, 6:9]
            sites = torch.cat(
                (
                    (sites[:, :3] * span - black * mask) / width,
                    (sites[:, 3:6] * span - black * mask) / width,
                    sites[:, 6:],
                ),
                1,
            )
            span, anchor = width, anchor - black
        photometry = torch.cat(
            (torch.asinh(-black / span), torch.asinh((1 - black) / span), family, camera), 1
        )
        # Six aligned CFA planes plus fifteen black/white/noise and camera coefficients
        # use the exact trained donor ordering. Remaining inputs initially have zero gain.
        if spectral_cues is not None:
            bands = spectral_cues
        else:
            bands = (
                measurement_features(z, colors, packed >= cutoff, noise, self.color_gate)
                if self.use_spectrum
                else sites.new_zeros(b, 9, h, w)
            )
        extra = torch.cat(
            (sites[:, :3], sites[:, 9:], metadata[:, 14:, None, None].expand(-1, -1, h, w), bands),
            1,
        )
        features = torch.cat((sites[:, 3:9], photometry.expand(-1, -1, h, w), extra), 1)
        pad = (0, -w % 8, 0, -h % 8)

        def padded(x):
            return F.pad(x, pad, mode="replicate") if any(pad) else x

        latent = []
        handle = (
            self.backbone.m_body.register_forward_hook(lambda module, args, y: latent.append(y))
            if self.training
            else None
        )
        try:
            optics = None
            if hasattr(self.backbone, "optical_conditioning"):
                from .optical_conditioning import optical_coordinates

                optics = F.avg_pool2d(padded(optical_coordinates(flow, blur, psf_support)), 2)
            with torch.autocast(z.device.type, enabled=False):
                head = self.stem(features.float())
            rgb = padded(anchor / span)
            sigma = padded((noise / span).expand(-1, 1, h, w))
            head = padded(head)
            prepared = None
            if native_psf_gain is not None:
                from .optical_conditioning import limited_psf_head

                with torch.autocast(z.device.type, enabled=False), ieee_fp32():
                    projection = self.backbone.m_head(torch.cat((rgb.float(), sigma.float()), 1))
                    prepared = limited_psf_head(projection + head, padded(native_psf_gain))
                head = None
            with (
                torch.autocast("cuda", torch.bfloat16)
                if self.training and z.is_cuda
                else nullcontext()
            ):
                prediction = self.backbone(
                    rgb,
                    sigma,
                    head_offset=head,
                    prepared_head=prepared,
                    optical_coordinates=optics,
                    output_psf=(
                        padded(output_psf)
                        if output_psf is not None and output_psf.shape[-2:] == (h, w)
                        else output_psf
                    ),
                )
        finally:
            if handle is not None:
                handle.remove()
        prediction = prediction[..., :h, :w]
        if getattr(getattr(self, "spectral_coordinates", None), "orientation_output", False):
            radiance, logits = prediction.split(3, dim=1)
            return black + span * radiance, latent[0] if latent else None, 2 * logits.sigmoid()
        restored = black + span * prediction
        return restored, latent[0] if latent else None
