"""Overlap the channel statistics on a 32-sensor-pixel grid at every scale."""

import argparse
import json
from pathlib import Path

from overlap import set_overlap
from probe import ROOT, SOURCE, digest, ieee_fp32, load_unified, photos, torch, wires


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(128,))
    p.add_argument("panel", choices=["wires", "photos"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    control = json.loads(SOURCE.read_text())
    for file, sha in control["sources_sha256"].items():
        assert digest(Path(file)) == sha
    ck = ROOT / "nafnet-envelope/nafnet-envelope-012000.safetensors"
    model, binding, _ = load_unified(ck, control["checkpoint_sha256"], device="cpu")
    set_overlap(model, args.width)
    with torch.inference_mode(), ieee_fp32():
        rows = (photos if args.panel == "photos" else wires)(model, control)
    receipt = {
        "source": digest(SOURCE),
        "checkpoint": binding["loaded_sha256"],
        "width": args.width,
        "stride": 32,
        "script": digest(Path(__file__)),
        "probe": digest(Path(__file__).with_name("probe.py")),
        "overlap": digest(Path(__file__).with_name("overlap.py")),
        "panel": args.panel,
        "rows": rows,
    }
    args.output.write_text(json.dumps(receipt, allow_nan=False) + "\n")
    print(args.width, args.panel, len(rows), flush=True)


if __name__ == "__main__":
    main()
