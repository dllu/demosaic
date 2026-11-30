"""Compact mmap-backed inference weights with explicit source identity."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .safety import writable_path


def load_safetensors(handle):
    # Bind the mmap and hash to the same open inode, including when a path is replaced.
    fd_path = Path("/proc/self/fd") / str(handle.fileno())
    if not fd_path.exists():
        from safetensors.torch import load

        payload = handle.read()
        header_size = int.from_bytes(payload[:8], "little")
        metadata = json.loads(payload[8 : 8 + header_size])["__metadata__"]
        weights = load(payload)
    else:
        with safe_open(str(fd_path), framework="pt", device="cpu") as archive:
            metadata = archive.metadata() or {}
            names = archive.keys()
            weights = {key: archive.get_tensor(key) for key in names}
    if metadata.get("format") != "demosaic-inference-v1" or metadata.get("selected") not in (
        "ema",
        "model",
    ):
        raise ValueError("Expected a demosaic inference safetensors checkpoint")
    return {
        "model_config": json.loads(metadata["model_config"]),
        "step": json.loads(metadata["step"]),
        metadata["selected"]: weights,
        "source_checkpoint_sha256": metadata["source_checkpoint_sha256"],
    }


def export(source, destination):
    destination = writable_path(destination)
    if (
        destination.suffix != ".safetensors"
        or destination.exists()
        or destination == Path(source).resolve()
    ):
        raise ValueError("Choose a new .safetensors path for inference weights")
    with Path(source).open("rb") as handle:
        state = torch.load(handle, map_location="cpu", weights_only=True)
        handle.seek(0)
        source_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    selected = "ema" if "ema" in state else "model"
    weights = {k: v.detach().contiguous() for k, v in state[selected].items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        tmp = Path(scratch) / "weights.safetensors"
        save_file(
            weights,
            str(tmp),
            metadata={
                "format": "demosaic-inference-v1",
                "model_config": json.dumps(state["model_config"]),
                "selected": selected,
                "step": json.dumps(state.get("step")),
                "source_checkpoint_sha256": source_sha,
            },
        )
        os.link(tmp, destination)
    return destination
