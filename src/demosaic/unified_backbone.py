"""Single-trunk, native-resolution restoration in calibrated signed GAT coordinates."""

import torch
from torch import nn
from torch.nn import functional as F

from .backbones.native_nafnet import NativeNAFTrunk
from .backbones.native_nafx import NativeNAFXTrunk
from .backbones.restormer import RestormerTrunk
from .bayer_geometry import rectified_phases
from .cfa import malvar, unpack
from .noiseless_optics import noiseless_projection
from .unified_frame import FrameUnifiedGAT
from .unified_gat import signed_gat
from .unified_radiometry import SensorRadiometry

DONORS = {
    "nafx": "0e29639ef455cd0630af5191d1c11fc571ab66fd21944a118a64bee1d9b67a7d",
    "nafnet": "cd685efaae01f7c4e9951f2deab05780079c8eb1e49ed664b72f6db04dabb445",
    "restormer": "4e2314dae77bb907184da6e2ac625b921491d6b33de26a52512eff1c6bb37fbd",
    "xrestormer": "0e29639ef455cd0630af5191d1c11fc571ab66fd21944a118a64bee1d9b67a7d",
}


class NativeSensorBackbone(SensorRadiometry, nn.Module):
    calibrated_detector = True
    sensor_frame_geometry = False
    set_noise = FrameUnifiedGAT.set_noise
    noise_scale = staticmethod(FrameUnifiedGAT.noise_scale)

    def __init__(self, family):
        super().__init__()
        if family not in DONORS:
            raise ValueError(f"Unknown transformer donor {family!r}")
        self.family = family
        if family == "nafx":
            self.backbone, width = NativeNAFXTrunk(), 32
        elif family == "nafnet":
            self.backbone, width = NativeNAFTrunk(), 64
        else:
            self.backbone, width = RestormerTrunk(spatial=family == "xrestormer"), 48
        self.stem = nn.Conv2d(12, width, 1)
        self.metadata = nn.Linear(15, width, bias=False)
        for parameter in (*self.stem.parameters(), *self.metadata.parameters()):
            nn.init.zeros_(parameter)
        self.register_buffer("radiometry", None, persistent=False)
        self.register_buffer("electron_anchors", None, persistent=False)
        self.shot, self.read = 0.0, 0.0
        self.optical_sigma = None
        self.saturation_cutoff = 1 - 0.5 / 65535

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
        saturation_cutoff=None,
        return_gat=False,
    ):
        b, _, h, w = packed.shape
        device = packed.device
        with torch.autocast(device.type, enabled=False):
            shot, read = [
                torch.as_tensor(v, device=device, dtype=torch.float32)
                .reshape(-1, 1, 1, 1)
                .expand(b, -1, -1, -1)
                for v in (self.shot, self.read)
            ]
            colors = colors.reshape(-1, 4).expand(b, 4)
            wb = packed.new_ones(b, 3) if wb is None else wb.reshape(-1, 3).expand(b, -1)
            matrix = torch.eye(3, device=device) if matrix is None else matrix
            cutoff = torch.as_tensor(
                self.saturation_cutoff if saturation_cutoff is None else saturation_cutoff,
                device=device,
            )
            if cutoff.ndim == 1:
                cutoff = cutoff.reshape(1, -1, 1, 1)
            z = signed_gat(packed, shot, read)
            noise = self.noise_scale(shot, read)
            black, span = self.exposure_coordinates(shot, read, noise)
            flow = lens_offsets
            if flow is not None and prior_present is not None:
                flow = flow * torch.as_tensor(prior_present, device=device).reshape(-1, 1, 1, 1)
            aligned = z if flow is None else rectified_phases(z, colors, flow)
            balance = torch.where(shot.reshape(b, 1) == 0, wb, 1)
            anchor = malvar(aligned, colors, balance)
            masks = F.one_hot(colors, 3).transpose(1, 2).reshape(b * 3, 4, 1, 1).float()
            masks = unpack(masks.expand(-1, -1, h, w)).reshape(b, 3, 2 * h, 2 * w)
            measured = unpack((z - black) / span)
            registered = measured if flow is None else unpack((aligned - black) / span)
            sites = torch.cat(
                (
                    measured * masks,
                    registered * masks,
                    masks,
                    unpack((packed >= cutoff).float()) * masks,
                ),
                1,
            )
            read_e = torch.where(shot > 0, read.sqrt() / shot.clamp_min(1e-12), 0)
            metadata = torch.cat(
                (
                    wb.clamp_min(1e-6).log2(),
                    matrix.reshape(-1, 9).expand(b, -1),
                    (noise / span).flatten(1),
                    read_e.log1p().flatten(1),
                    shot.sqrt().flatten(1),
                ),
                1,
            )
            # The pretrained RGB encoder expects display-range numbers. Preserve
            # out-of-range radiance in the anchor and signed measurement stem.
            x = self.backbone.embed(((anchor - black) / span).clamp(0, 1))
            features = x + self.stem(sites) + self.metadata(metadata)[:, :, None, None]
            conditioning = ()
            if hasattr(self, "sensor_film"):
                code = torch.cat((metadata, span.log().flatten(1)), 1)
                conditioning = (self.sensor_film(code),)
        residual = self.sensor_residual(features, *conditioning)
        with torch.autocast(device.type, enabled=False):
            restored = anchor + span * residual
            # Only a quantization-only acquisition can constrain a detector site exactly.
            scalar = isinstance(self.shot, (float, int)) and isinstance(self.read, (float, int))
            if not scalar or self.shot == self.read == 0:
                sigma = self.optical_sigma if blur_sigma is None else blur_sigma
                sigma = (
                    packed.new_zeros(b, 3, 1, 1)
                    if sigma is None
                    else torch.as_tensor(sigma, device=device)
                    .reshape(-1, 3, 1, 1)
                    .clamp_min(0)
                    .expand(b, -1, -1, -1)
                )
                if flow is None:
                    flow = packed.new_zeros(1, 4, 1, 1).expand(b, 4, 2 * h, 2 * w)
                restored = noiseless_projection(
                    restored, packed, colors, wb, flow, sigma, cutoff, shot, read
                )
            return restored if return_gat else signed_gat(restored, shot, read, inverse=True)

    def sensor_residual(self, features, *conditioning):
        # Bound the *composed* receptive field. Local attention alone still
        # relays a lamp through many successive windows. Large inputs use
        # 256-pixel cores and 64 pixels of real surrounding sensor context.
        h, w = features.shape[-2:]
        if max(h, w) <= 384:
            return self.patch_residual(features, *conditioning)
        rows = []
        for y in range(0, h, 256):
            row = []
            for x in range(0, w, 256):
                y0, x0 = max(0, y - 64), max(0, x - 64)
                y1, x1 = min(h, y + 256), min(w, x + 256)
                patch = features[..., y0 : y1 + 64, x0 : x1 + 64]
                restored = self.patch_residual(patch, *conditioning)
                row.append(restored[..., y - y0 : y1 - y0, x - x0 : x1 - x0])
            rows.append(torch.cat(row, -1))
        return torch.cat(rows, -2)

    def patch_residual(self, features, *conditioning):
        h, w = features.shape[-2:]
        divisor = self.backbone.divisor
        pad = (0, -w % divisor, 0, -h % divisor)
        if any(pad):
            features = F.pad(features, pad, mode="replicate")
        device = features.device.type
        dtype = (
            torch.get_autocast_dtype(device)
            if torch.is_autocast_enabled(device)
            else features.dtype
        )
        features = features.to(dtype).contiguous(memory_format=torch.channels_last)
        engine = getattr(self, "neural_engine", None)
        condition = tuple(code.to(dtype).contiguous() for code in conditioning)
        hidden = (
            engine(features, *condition)
            if engine is not None and engine.accepts(features)
            else self.backbone(features, *condition)
        )
        with torch.autocast(device, enabled=False):
            return self.backbone.residual(hidden.float())[..., :h, :w]
