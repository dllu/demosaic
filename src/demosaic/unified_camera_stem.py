"""Joint restoration initialized with the trained RGB trunk and calibrated sensor projection."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .native_spectrum import measurement_features
from .pretrained_rgb import RgbRestorationTrunk
from .unified_frame import FrameUnifiedGAT, WindowAttention
from .unified_gat import LensEncoder


class CalibratedLens(LensEncoder):
    def __init__(self):
        super().__init__(measured_flow=True)
        self.displacement_gain = nn.Parameter(torch.zeros(2))
        self.log_blur_gain = nn.Parameter(torch.tensor(-4.0))

    def forward(self, z, colors, supplied, available, noise):
        flow, blur = super().forward(z, colors, supplied, available, noise)
        base = supplied * available
        blind, correction = self.displacement_gain.tanh().unbind()
        gain = torch.lerp(blind, correction, available)
        return base + gain * (flow - base), blur * self.log_blur_gain.sigmoid()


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
            black, width = self.photometric_coordinates(noise)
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
            with torch.autocast(z.device.type, enabled=False):
                head = self.stem(features.float())
            with (
                torch.autocast("cuda", torch.bfloat16)
                if self.training and z.is_cuda
                else nullcontext()
            ):
                prediction = self.backbone(
                    padded(anchor / span),
                    padded((noise / span).expand(-1, 1, h, w)),
                    head_offset=padded(head),
                )
        finally:
            if handle is not None:
                handle.remove()
        restored = black + span * prediction[..., :h, :w]
        if self.project_noiseless:
            # Ordinary RAW inference supplies scalar camera noise. Avoid both a
            # host/GPU synchronization and an optical forward pass in that case.
            scalar_profile = isinstance(self.shot, (int, float)) and isinstance(
                self.read, (int, float)
            )
            if not scalar_profile or self.shot == self.read == 0:
                from .noiseless_optics import noiseless_projection

                restored = noiseless_projection(
                    restored, packed, colors, metadata[:, :3].exp2(), flow, blur, cutoff, shot, read
                )
        return restored, latent[0] if latent else None
