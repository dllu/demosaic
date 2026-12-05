"""Disable the trained non-local bottleneck contribution for a matched native RAW replay."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from fixed_qualitative import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("The ablation requires a separate output file")
    with safe_open(args.checkpoint, framework="pt") as handle:
        metadata = handle.metadata()
    if metadata.get("architecture") != "FrameUnifiedGAT":
        parser.error("Expected the sensor-frame DRUNet")
    state = load_file(args.checkpoint)
    spectrum = metadata.get("bottleneck") == "green-spectrum"
    name = "spectrum.projection.weight" if spectrum else "backbone.m_body.nonlocal.project.weight"
    projection = state[name]
    active = int(projection.count_nonzero())
    if not active:
        raise ValueError("The source bottleneck projection already vanishes")
    source = sha(args.checkpoint)
    metadata.update(
        ablation="zero green-spectrum projection"
        if spectrum
        else "zero attention output projection",
        ablation_source=source,
    )
    projection.zero_()
    save_file(state, args.output, metadata=metadata)
    receipt = dict(
        source_checkpoint_sha256=source,
        checkpoint_sha256=sha(args.output),
        altered_tensor=name,
        changed_parameters=active,
        total_parameters=sum(p.numel() for p in state.values()),
    )
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
