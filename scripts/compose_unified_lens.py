"""Reproduce an isolated lens-encoder study against its exact restoration parent."""

import argparse
import json
import struct
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save

from fixed_qualitative import sha


def compose(parent, component, output):
    with safe_open(parent, framework="pt") as src, safe_open(component, framework="pt") as delta:
        metadata = src.metadata()
        fit = delta.metadata()
        if (
            metadata.get("architecture") != "UnifiedPhysicsGAT"
            or metadata.get("storage") != "FP16"
            or metadata.get("source_fp32_ema_sha256") != fit.get("parent")
            or fit.get("component") != "UnifiedGAT.lens"
        ):
            raise ValueError("Lens study requires its matching FP16 restoration parent")
    tensors = load_file(parent)
    changes = {"lens." + k: v for k, v in load_file(component).items()}
    if set(changes) != {k for k in tensors if k.startswith("lens.")}:
        raise ValueError("Incomplete or incompatible lens encoder")
    for name, value in changes.items():
        if value.shape != tensors[name].shape:
            raise ValueError(f"Incompatible tensor shape for {name}")
        tensors[name] = value.to(tensors[name].dtype)
    metadata.pop("source_fp32_ema_sha256")
    metadata.update(parent=sha(parent), component_sha256=sha(component), step=fit["step"])
    # Canonicalize the metadata order so a replay reproduces the published checkpoint hash.
    data = save(tensors, metadata)
    header_size = struct.unpack("<Q", data[:8])[0]
    header = json.dumps(
        json.loads(data[8 : 8 + header_size]), sort_keys=True, separators=(",", ":")
    ).encode()
    header += b" " * (-len(header) % 8)
    with output.open("wb") as stream:
        stream.write(struct.pack("<Q", len(header)))
        stream.write(header)
        stream.write(memoryview(data)[8 + header_size :])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "component", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    compose(args.parent, args.component, args.output)
