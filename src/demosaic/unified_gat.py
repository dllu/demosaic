"""A single encoder-decoder from signed generalized Anscombe Bayer samples to camera RGB."""

import torch
from torch import nn
from torch.nn import functional as F

from .bayer_geometry import measured_color_flow, rectified_phases
from .cfa import malvar
from .pretrained_rgb import RgbRestorationTrunk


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
        # An ADC-only channel is the identity. Do not backpropagate through an
        # inactive sqrt(0), whose infinite derivative can turn its zero gradient into NaN.
        magnitude = argument.abs()
        positive = (a > 0) & (magnitude > 0)
        root = torch.where(positive, torch.where(positive, magnitude, 1.0).sqrt(), 0.0)
        denominator = (root + baseline).clamp_min(torch.finfo(x.dtype).tiny)
        result = torch.where(
            argument >= 0, x * (white / denominator), -(root + baseline) * (white / safe_a)
        )
        return torch.where(a > 0, result, x)


class LensEncoder(nn.Module):
    """Estimate smooth red/blue displacements and RGB blur on the detector grid."""

    def __init__(self, *, measured_flow=False):
        super().__init__()
        self.measured_flow = measured_flow
        self.encoder = nn.Sequential(
            nn.Conv2d(17, 40, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(40, 48, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(48, 64, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(64, 64, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(64, 7, 3, padding=1),
        )
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
        with torch.no_grad():
            self.encoder[-1].bias[4:].fill_(-2)

    def forward(self, z, colors, supplied, available, noise):
        flow, blur, _ = self._estimate(z, colors, supplied, available, noise)
        return flow, blur

    def _estimate(self, z, colors, supplied, available, noise, *, need_features=False):
        h, w = z.shape[-2:]
        initial = supplied * available
        if self.measured_flow and torch.any(available < 1):
            initial = initial + (1 - available) * measured_color_flow(z, colors, noise)
        prior = F.avg_pool2d(initial if self.measured_flow else supplied, 2)
        detail = z - F.avg_pool2d(z, 5, 1, 2, count_include_pad=False)
        scale = noise + 0.002
        features = torch.cat(
            (
                z,
                torch.asinh(detail / scale),
                prior * 0.25,
                (colors.float() - 1)[:, :, None, None].expand(-1, -1, h, w),
                available.expand(-1, -1, h, w),
            ),
            1,
        )
        hidden = None
        if need_features:
            for layer in self.encoder[:-1]:
                features = layer(features)
            estimate = self.encoder[-1](features).float()
            hidden = features.float().mean((-2, -1))
        else:
            estimate = self.encoder(features).float()
        estimate = F.interpolate(
            estimate, size=(2 * h, 2 * w), mode="bilinear", align_corners=False
        )
        flow = initial + estimate[:, :4].tanh() * (4.5 - 3.25 * available)
        return flow, F.softplus(estimate[:, 4:]), hidden


class UnifiedGAT(nn.Module):
    """One full-resolution DRUNet-scale restoration, conditioned before its encoder."""

    def __init__(self, *, normalize=True, measured_flow=False):
        super().__init__()
        self.normalize = normalize
        self.lens = LensEncoder(measured_flow=measured_flow)
        self.backbone = RgbRestorationTrunk(hidden_autocast=True, middle_skip_fp32=True)
        # Embed original CFA phases, four saturation flags and optics into the first feature map.
        self.condition = nn.Conv2d(27, 64 * 4, 3, padding=1, bias=False)
        nn.init.zeros_(self.condition.weight)
        self.shot, self.read, self.optical_sigma = 0.0, 0.0, None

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
        blur_sigma=None,
        normalization_scale=None,
        return_gat=False,
        return_aux=False,
    ):
        b, _, h, w = packed.shape
        device = packed.device
        colors = colors.reshape(-1, 4).expand(b, -1)

        def batch_value(x):
            return (
                torch.as_tensor(x, device=device, dtype=torch.float32)
                .reshape(-1, 1, 1, 1)
                .expand(b, -1, -1, -1)
            )

        shot, read = batch_value(self.shot), batch_value(self.read)
        wbs = packed.new_ones(b, 3) if wb is None else wb.reshape(-1, 3).expand(b, -1)
        z = signed_gat(packed, shot, read)
        c = read + 0.375 * shot.square()
        noise = torch.where(shot > 0, ((shot + c).sqrt() + c.sqrt()) / 2, read.sqrt())
        if prior_present is None:
            prior_present = float(lens_offsets is not None)
        available = batch_value(prior_present)
        supplied = z.new_zeros(b, 4, 2 * h, 2 * w) if lens_offsets is None else lens_offsets.float()
        flow, inferred_blur = self.lens(z, colors, supplied, available, noise)
        blur_sigma = self.optical_sigma if blur_sigma is None else blur_sigma
        if blur_sigma is None:
            blur, blur_known = inferred_blur, torch.zeros_like(available)
        else:
            blur_sigma = (
                torch.as_tensor(blur_sigma, device=device, dtype=torch.float32)
                .reshape(-1, 3, 1, 1)
                .expand(b, -1, -1, -1)
            )
            blur_known = (blur_sigma >= 0).all(1, keepdim=True).float()
            blur = torch.where(blur_known.bool(), blur_sigma, inferred_blur)
        with torch.autocast(device.type, enabled=False):
            aligned = rectified_phases(z, colors, flow)
            # Signed GAT is close to sqrt(radiance) in the shot-noise regime. The transferred
            # teacher uses unbalanced interpolation there and white-balanced linear ADC samples.
            balance = torch.where((shot == 0).reshape(b, 1), wbs, torch.ones_like(wbs))
            anchor = malvar(aligned, colors, balance)

            if self.normalize:
                offset = anchor.amin((1, 2, 3), keepdim=True)
                dynamic = anchor.amax((1, 2, 3), keepdim=True) - offset
                span = torch.maximum(dynamic, 8 * noise).clamp_min(1e-4)
                span = torch.where(
                    dynamic <= 1e-6, torch.maximum(8 * noise, torch.ones_like(span)), span
                )
            else:
                offset = torch.zeros_like(noise)
                span = torch.ones_like(noise)
            if normalization_scale is not None:
                span = span * batch_value(normalization_scale)

            def planes(v):
                return v.expand(-1, -1, h, w)

            features = torch.cat(
                (
                    (z - offset) / span,
                    (aligned - offset) / span,
                    (packed >= 1 - 1e-6).float(),
                    planes((colors.float() - 1)[:, :, None, None]),
                    F.avg_pool2d(flow, 2) * 0.25,
                    F.avg_pool2d(blur.expand(b, 3, 2 * h, 2 * w), 2) * 0.5,
                    planes(available),
                    planes(blur_known),
                    planes(shot.sqrt() * 15),
                    planes(read.sqrt() * 140),
                ),
                1,
            )
        head = F.pixel_shuffle(self.condition(features), 2)
        sigma = (noise / span).expand(b, 1, 2 * h, 2 * w)
        padding = (0, -2 * w % 8, 0, -2 * h % 8)
        # The RGB identity bypass always carries the full native-resolution observation.
        # All learned restoration is expressed by the single DRUNet output convolution.
        head = F.pad(head, padding, mode="replicate")
        signal = F.pad((anchor - offset) / span, padding, mode="replicate")
        sigma = F.pad(sigma, padding, mode="replicate")
        residual = self.backbone(signal, sigma, head_offset=head)[..., : 2 * h, : 2 * w]
        restored = anchor + span * residual
        value = restored if return_gat else signed_gat(restored, shot, read, inverse=True)
        return (
            (value, {"field": flow, "blur": inferred_blur, "anchor": anchor, "span": span})
            if return_aux
            else value
        )
