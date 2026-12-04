"""A small joint CFA inverse model conditioned on native, per-pixel lens geometry."""

import torch
from torch import nn
from torch.nn import functional as F


class CalibratedBayerModel(nn.Module):
    """Common geometry and radiometry of the native Bayer input and RGB output."""

    def forward(self, raw, offsets, colors, wb, shot, read):
        batch, h, w = raw.shape
        if h % 2 or w % 2:
            raise ValueError("Expected even, phase-aligned sensor window")
        packed = F.pixel_unshuffle(raw[:, None], 2)
        phase_wb = wb.gather(1, colors)
        values = ((packed * phase_wb[:, :, None, None]).clamp_min(0) + 1e-6).sqrt()
        # Pull every CFA phase separately. Standard Bayer interpolation assumes
        # these lookup positions coincide across channels.
        yy, xx = torch.meshgrid(
            torch.arange(h, device=raw.device, dtype=raw.dtype),
            torch.arange(w, device=raw.device, dtype=raw.dtype),
            indexing="ij",
        )
        zero = torch.zeros_like(offsets[:, 0])
        dx = torch.stack((offsets[:, 0], zero, offsets[:, 2]), dim=1)
        dy = torch.stack((offsets[:, 1], zero, offsets[:, 3]), dim=1)
        idx = colors[:, :, None, None].expand(-1, -1, h, w)
        phase = torch.arange(4, device=raw.device)[None, :, None, None]
        gx = (xx + dx.gather(1, idx) - phase % 2 + 1) * 2 / w - 1
        gy = (yy + dy.gather(1, idx) - phase // 2 + 1) * 2 / h - 1
        grid = torch.stack((gx, gy), dim=-1).reshape(batch * 4, h, w, 2)
        planes = F.grid_sample(
            values.reshape(batch * 4, 1, h // 2, w // 2),
            grid,
            padding_mode="border",
            align_corners=False,
        ).reshape(batch, 4, h, w)
        ordered = colors.argsort(dim=1, stable=True)[:, :, None, None].expand_as(planes)
        planes = planes.gather(1, ordered)
        base = torch.stack((planes[:, 0], planes[:, 1:3].mean(1), planes[:, 3]), dim=1)
        noise = torch.stack((shot.sqrt(), read.clamp_min(0).pow(0.25)), 1)
        signals = torch.cat(
            (
                F.pixel_unshuffle(planes, 2),
                values,
                F.avg_pool2d(offsets, 2),
                colors[:, :, None, None].expand_as(values) - 1,
                noise[:, :, None, None].expand(-1, -1, h // 2, w // 2),
            ),
            1,
        )
        correction = self.predict_correction(signals)
        restored = base + F.pixel_shuffle(correction, 2).float()
        return (restored.clamp_min(0).square() - 1e-6) / wb[:, :, None, None]


class CalibratedReconstruction(CalibratedBayerModel):
    def __init__(self, width=48, depth=6):
        super().__init__()
        # Four rectified CFA planes at four output phases, four untouched sensor
        # planes, four lens-offset channels, Bayer identity, shot and read noise.
        self.stem = nn.Conv2d(16 + 4 + 4 + 4 + 2, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, 3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(width, width, 3, padding=1),
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Conv2d(width, 12, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def predict_correction(self, signals):
        hidden = self.stem(signals)
        for block in self.blocks:
            hidden = hidden + 0.2 * block(hidden)
        return self.head(hidden)
