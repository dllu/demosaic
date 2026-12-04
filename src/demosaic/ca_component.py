"""Apply the learned CFA component on absolute, overlapping sensor windows."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .ca_network import CalibratedReconstruction
from .formats import bayer_phases

BUNDLED = Path(__file__).with_name("weights") / "ca-corpus-v1.safetensors"
BUNDLED_SHA256 = "0b0aa4dc0525c4f50c44b24d22d5b529d480457f33f5b4fb9a749c3888a725fe"


def load_component(path, device):
    path = Path(path) if path else BUNDLED
    with Path(path).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if path.resolve() == BUNDLED.resolve() and digest != BUNDLED_SHA256:
        raise ValueError("Unexpected bundled CA component hash")
    network = CalibratedReconstruction().to(device).eval()
    network.load_state_dict(load_file(path))
    return network, digest


@torch.inference_mode()
def predict_region(net, raw, profile, roi, pattern, wb, shot, read):
    """Render a region with a real halo and phase-preserving boundary extension."""
    x, y, w, h = roi
    m = profile.halo(raw.shape) + 16
    l, t = max(0, (x - m) // 2 * 2), max(0, (y - m) // 2 * 2)
    right, bottom = (
        min(raw.shape[1], (x + w + m + 1) // 2 * 2),
        min(raw.shape[0], (y + h + m + 1) // 2 * 2),
    )
    patch = raw[t:bottom, l:right]
    if patch.shape[0] % 2 or patch.shape[1] % 2:
        patch = np.pad(patch, ((0, patch.shape[0] % 2), (0, patch.shape[1] % 2)), mode="reflect")
    yy, xx = np.mgrid[t : t + patch.shape[0], l : l + patch.shape[1]]
    maps = np.stack([offset for c in (0, 2) for offset in profile.offset(xx, yy, raw.shape, c)])
    device = next(net.parameters()).device

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    colors = torch.tensor([bayer_phases(pattern)], device=device)
    result = net(
        tensor(patch)[None],
        tensor(maps)[None],
        colors,
        tensor(wb).reshape(1, 3),
        tensor([shot]),
        tensor([read]),
    )[0]
    return result[:, y - t : y - t + h, x - l : x - l + w].cpu().numpy()
