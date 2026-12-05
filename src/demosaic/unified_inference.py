"""Load the independent signed-GAT network and its optional metadata-only lens field."""

import hashlib
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .unified_gat import UnifiedGAT


def load_unified(path, expected_sha256, device=None):
    path = Path(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError("Unified GAT checkpoint hash mismatch")
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    if metadata.get("architecture") != "UnifiedGAT" or metadata.get("weights") != "EMA":
        raise ValueError("Expected a standalone UnifiedGAT EMA checkpoint")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    basis = metadata.get("input_basis", "color-dc")
    if basis not in {"color-dc", "noise-contrast"}:
        raise ValueError(f"Unrecognized UnifiedGAT input basis {basis}")
    model = UnifiedGAT(noise_contrasts=basis == "noise-contrast")
    model.load_state_dict(load_file(path))
    model.to(device=device, memory_format=torch.channels_last).eval()
    policy = {
        "tile": 768,
        "overlap": 128,
        "batch_size": 2,
        "device": device,
        "precision": "float16" if device == "cuda" else "float32",
    }
    return model, {"loaded_sha256": digest, "step": int(metadata["step"])}, policy


def camera_prior(path, shape, policy="auto", *, camera=True):
    if policy not in {"auto", "embedded", "blind"}:
        raise ValueError("Unknown CA prior policy")
    if camera and policy != "blind":
        from .optical_calibration import embedded_field

        try:
            field, description = embedded_field(path, shape)
            return field, {"prior": "embedded", "source": description, "profile": vars(field)}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if policy == "embedded":
                raise ValueError(
                    f"Could not read an embedded lens prior from {path}: {error}"
                ) from error
    elif policy == "embedded":
        raise ValueError("An embedded lens prior requires a supported camera RAW")
    return None, {"prior": "blind", "profile": None}
