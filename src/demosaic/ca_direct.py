"""End-to-end calibrated Bayer reconstruction, with no demosaiced input."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .ca_network import CalibratedBayerModel
from .inference import validate_sensor_roi


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return x + 0.25 * self.layers(x)


class DirectCA(CalibratedBayerModel):
    """Fuse raw and rectified phases at three scales, predicting all camera RGB."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(30, 48, 3, padding=1), Residual(48), Residual(48))
        self.mid = nn.Sequential(nn.Conv2d(48, 64, 2, 2), Residual(64), Residual(64))
        self.deep = nn.Sequential(nn.Conv2d(64, 96, 2, 2), Residual(96), Residual(96), Residual(96))
        self.up_mid = nn.Sequential(nn.Conv2d(96, 256, 1), nn.PixelShuffle(2))
        self.up_fine = nn.Sequential(Residual(64), nn.Conv2d(64, 192, 1), nn.PixelShuffle(2))
        self.output = nn.Sequential(Residual(48), Residual(48), nn.Conv2d(48, 12, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def predict_correction(self, signals):
        h, w = signals.shape[-2:]
        signals = F.pad(signals, (0, -w % 4, 0, -h % 4), mode="replicate")
        local = self.fine(signals.contiguous(memory_format=torch.channels_last))
        mid = self.mid(local)
        mid = mid + self.up_mid(self.deep(mid))
        return self.output(local + self.up_fine(mid))[:, :, :h, :w]


BUNDLED = Path(__file__).with_name("weights") / "ca-direct-v1.safetensors"


def load_direct(path, device):
    path = Path(path) if path else BUNDLED
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    model = DirectCA().to(device=device, memory_format=torch.channels_last).eval()
    model.load_state_dict(load_file(path))
    return model, digest


@torch.inference_mode()
def restore_direct(
    model,
    raw,
    colors,
    *,
    profile,
    wb,
    shot,
    read,
    roi=None,
    tile=512,
    grid_shift=0,
    device=None,
    matrix=None,
):
    """Run finite-context tiles aligned to the network's absolute 8-pixel grid."""
    shape = raw.shape
    x0, y0, width, height = (
        validate_sensor_roi(roi, shape) if roi is not None else (0, 0, shape[1], shape[0])
    )
    if tile < 8 or tile % 8 or grid_shift % 8:
        raise ValueError("Tile and grid shift must align to eight sensor pixels")
    raw = np.asarray(raw)
    result = torch.empty(3, height, width)
    device = next(model.parameters()).device
    colors = torch.as_tensor(colors, device=device).reshape(1, 4)
    gains = (1, 1, 1) if wb is None else wb
    wb = torch.as_tensor(gains, device=device, dtype=torch.float32).reshape(1, 3)
    shot, read = (torch.as_tensor([v], device=device, dtype=torch.float32) for v in (shot, read))
    # The encoder/decoder has a radius below 80 sensor pixels, plus the lens lookup.
    halo = 88 + profile.halo(shape)
    xend, yend = x0 + width, y0 + height
    for top in range(y0 // tile * tile, yend, tile):
        for left in range((x0 - grid_shift) // tile * tile + grid_shift, xend, tile):
            x, y = max(x0, left), max(y0, top)
            r, b = min(xend, left + tile), min(yend, top + tile)
            l, t = max(0, (x - halo) // 8 * 8), max(0, (y - halo) // 8 * 8)
            right, bottom = (
                min(shape[1], (r + halo + 7) // 8 * 8),
                min(shape[0], (b + halo + 7) // 8 * 8),
            )
            patch = raw[t:bottom, l:right]
            if patch.shape[0] % 2 or patch.shape[1] % 2:
                patch = np.pad(
                    patch, ((0, patch.shape[0] % 2), (0, patch.shape[1] % 2)), mode="reflect"
                )
            yy, xx = np.mgrid[t : t + patch.shape[0], l : l + patch.shape[1]]
            maps = np.stack([v for c in (0, 2) for v in profile.offset(xx, yy, shape, c)]).astype(
                "f"
            )
            out = model(
                torch.as_tensor(patch, device=device).float()[None],
                torch.from_numpy(maps).to(device)[None],
                colors,
                wb,
                shot,
                read,
            )
            result[:, y - y0 : b - y0, x - x0 : r - x0] = out[
                0, :, y - t : b - t, x - l : r - l
            ].cpu()
    return result, {
        "joint_ca": {
            "method": "direct-calibrated-cfa",
            "sensor_xywh": [x0, y0, width, height],
            "profile": vars(profile),
        }
    }


def capture_field(path, raw, pattern, shot, read, *, camera):
    from .ca_edges import refine_profile
    from .lateral_ca import RadialCA

    nominal = RadialCA((0, 1), (0, 0), (0, 0))
    source = "identity"
    if camera and Path(path).suffix.lower() == ".raf":
        try:
            nominal = RadialCA.from_raf(path)
            source = "embedded Fuji radial table"
        except ValueError:
            source = "no supported embedded profile"
    fitted, residual = (
        refine_profile(np.asarray(raw), pattern, nominal, shot, read) if camera else (nominal, None)
    )
    return fitted, {
        "nominal_source": source,
        "embedded_profile": vars(nominal),
        "residual_fit": residual,
    }
