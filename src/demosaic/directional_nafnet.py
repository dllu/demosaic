"""Local directional optical corrections with measured, clipped-aware Bayer guidance."""

import torch
from torch import nn
from torch.nn import functional as F

from .bayer_geometry import rectified_phases
from .cfa import unpack
from .native_detail import DetailNAFNet
from .sensor_optics import DetectorGrid, guided_phase_rectification
from .unified_gat import signed_gat


def directional_bands(z):
    """Three components of the symmetric second difference in sensor coordinates."""
    p = F.pad(z, (1, 1, 1, 1), mode="replicate")
    xx = z - 0.5 * (p[..., 1:-1, 2:] + p[..., 1:-1, :-2])
    yy = z - 0.5 * (p[..., 2:, 1:-1] + p[..., :-2, 1:-1])
    xy = 0.25 * ((p[..., 2:, 2:] - p[..., 2:, :-2]) - (p[..., :-2, 2:] - p[..., :-2, :-2]))
    return xx, yy, xy


class DirectionalNAFNet(DetailNAFNet):
    def __init__(self, likelihood):
        super().__init__(likelihood)
        self.joint_bound = False
        self.directional_gain = 1.0
        # RGB, Hessian, widths, offsets, evidence from the detector and noise.
        self.directional_head = nn.Sequential(
            nn.Conv2d(23, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, padding_mode="replicate", groups=24),
            nn.SiLU(),
            nn.Conv2d(24, 12, 1),
        )
        nn.init.zeros_(self.directional_head[-1].weight)
        nn.init.zeros_(self.directional_head[-1].bias)

    def enable_stage_film(self):
        # The 15 calibrated stem features plus log exposure span. Only the
        # projections onto the first normalization in each stage start at zero.
        self.sensor_film = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.backbone.enable_stage_film()

    def set_pool_windows(self, windows):
        """Express each pooling width in sensor pixels, mirrored across the decoder."""
        if (
            not isinstance(windows, list)
            or len(windows) != 5
            or any(type(w) is not int or w not in (64, 128) for w in windows)
        ):
            raise ValueError("Expected five 64 or 128 px sensor windows")
        for index, group in enumerate(block_groups(self)):
            level = min(index, 8 - index)
            for block in group:
                block.sca[0].window = windows[level] >> level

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
        return_stages=False,
    ):
        (z, base), clean = super().forward(
            packed,
            variance,
            colors,
            wb,
            matrix,
            lens_offsets=lens_offsets,
            prior_present=prior_present,
            blur_sigma=blur_sigma,
            saturation_cutoff=saturation_cutoff,
            return_gat=True,
            return_base=True,
            return_clean=True,
        )
        grid = flow = None
        sigma = self.optical_sigma if blur_sigma is None else blur_sigma
        if return_stages:
            optical = proposal = z
        if sigma is not None or lens_offsets is not None:
            b, _, h, w = z.shape
            with torch.autocast(z.device.type, enabled=False):

                def scalar(x):
                    return torch.as_tensor(x, device=z.device, dtype=z.dtype).reshape(-1, 1, 1, 1)

                widths = (
                    z.new_zeros(1, 3, 1, 1)
                    if sigma is None
                    else scalar(sigma).reshape(-1, 3, 1, 1).clamp(0, 3)
                )
                widths = widths.expand(b, 3, h, w)
                shot, read = map(scalar, (self.shot, self.read))
                noise = self.noise_scale(shot, read)
                flow = z.new_zeros(1, 4, 1, 1) if lens_offsets is None else lens_offsets.float()
                if prior_present is not None:
                    flow = flow * scalar(prior_present)
                flow = flow.expand(b, 4, h, w)
                guide = z.new_zeros(b, 1, h, w)
                if lens_offsets is not None:
                    cutoff = (
                        self.saturation_cutoff if saturation_cutoff is None else saturation_cutoff
                    )
                    cutoff = torch.as_tensor(cutoff, device=z.device)
                    if cutoff.ndim == 1:
                        cutoff = cutoff.reshape(1, -1, 1, 1)
                    colors = colors.reshape(-1, 4).expand(b, -1)
                    grid = DetectorGrid(packed, colors, flow)
                    sites = signed_gat(clean, shot, read)
                    guided = guided_phase_rectification(
                        sites, colors, flow, noise, grid, clipped=packed >= cutoff
                    )
                    guide = unpack(guided - rectified_phases(sites, colors, flow))
                bands = directional_bands(z)
                amplitude = flow.abs().amax(1, keepdim=True).clamp_max(1)
                features = torch.cat(
                    (
                        z,
                        *bands,
                        widths,
                        flow.clamp(-4, 4),
                        guide,
                        noise.expand(b, 1, h, w),
                        read.sqrt().expand(b, 1, h, w),
                        amplitude,
                    ),
                    1,
                )
            wx, wy, wxy, wg = self.directional_head(features).float().tanh().chunk(4, 1)
            # Preserve the blind path exactly. Suppress extrapolation beyond the local range.
            detail = widths.clamp_max(1) * (wx * bands[0] + wy * bands[1] + wxy * bands[2])
            # Plaque diagnostic. Keep the measured Bayer correction and joint bounds intact.
            if self.directional_gain != 1.0:
                detail = detail * self.directional_gain
            change = detail + wg * amplitude * guide
            reference = base if self.joint_bound else z
            if return_stages:
                proposal = z + change
            low = -F.max_pool2d(-reference, 5, 1, 2)
            high = F.max_pool2d(reference, 5, 1, 2)
            allowance = 0.005 * (high - low)
            z = z + change.clamp(low - z - allowance, high - z + allowance)
        if hasattr(self, "innovation") or hasattr(self, "sensor_decoder"):
            with torch.autocast(z.device.type, enabled=False):

                def scalar_input(value):
                    return torch.as_tensor(value, device=z.device, dtype=torch.float32).reshape(
                        -1, 1, 1, 1
                    )

                shot_v, read_v = scalar_input(self.shot), scalar_input(self.read)
                cutoff = self.saturation_cutoff if saturation_cutoff is None else saturation_cutoff
                cutoff = torch.as_tensor(cutoff, device=z.device)
                if cutoff.ndim == 1:
                    cutoff = cutoff.reshape(1, -1, 1, 1)
                psf = (
                    z.new_zeros(1, 3, 1, 1)
                    if sigma is None
                    else scalar_input(sigma).reshape(-1, 3, 1, 1).clamp(0, 3)
                )
                phases = colors.reshape(-1, 4).expand(len(z), 4)
                if hasattr(self, "innovation"):
                    z = self.innovation(
                        z,
                        clean,
                        phases,
                        packed < cutoff,
                        shot_v,
                        read_v,
                        flow if grid is not None else None,
                        psf,
                        grid,
                    )
                else:
                    offsets = z.new_zeros(1, 4, 1, 1) if grid is None else flow
                    z = self.sensor_decoder(
                        z,
                        base,
                        clean,
                        phases,
                        packed < cutoff,
                        shot_v,
                        read_v,
                        offsets,
                        psf,
                    )
        if return_stages:
            if not return_gat:
                raise ValueError("Optical intermediates require signed GAT coordinates")
            return z, {"base": base, "optical": optical, "proposal": proposal}
        return z if return_gat else signed_gat(z, self.shot, self.read, inverse=True)


def block_groups(model):
    trunk = model.backbone
    return [*trunk.encoders, trunk.middle_blks, *trunk.decoders]


def shrink(model, selection):
    """Remove complete residual blocks without changing Bayer features or channel layout."""
    groups = block_groups(model)
    if len(selection) != len(groups):
        raise ValueError("Incomplete student depth specification")
    # Selective students preserve the decoder and the first three encoders.
    # The 28- and 30-block variants restore two and four final encoder blocks.
    depths = [len(g) for g in groups]
    selective = [d // 2 if i in (3, 4) else d for i, d in enumerate(depths)]
    if [len(x) for x in selection] not in (
        [d // 2 for d in depths],
        selective,
        depths,  # Intact 36-block control with the same conditioning as the student.
        [d + 2 if i == 3 else d for i, d in enumerate(selective)],
        [d // 2 if i == 4 else d for i, d in enumerate(depths)],
    ):
        raise ValueError("Invalid student group depths")
    for group, indices in zip(groups, selection, strict=True):
        if (
            any(type(i) is not int or not 0 <= i < len(group) for i in indices)
            or sorted(set(indices)) != indices
        ):
            raise ValueError("Invalid student block selection")
    for group, indices in zip(groups, selection, strict=True):
        for i in reversed(range(len(group))):
            if i not in indices:
                del group[i]
