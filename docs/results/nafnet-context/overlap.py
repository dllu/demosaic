"""Overlap the channel statistics on a 32-sensor-pixel grid at every scale."""

import argparse
import json
from pathlib import Path

from probe import ROOT, SOURCE, digest, ieee_fp32, load_unified, photos, torch, wires
from torch.nn import functional as F

from demosaic.directional_nafnet import block_groups


class SlidingMean(torch.nn.Module):
    def __init__(self, kernel, stride):
        super().__init__()
        self.kernel = kernel
        # The block upsamples by this factor before applying the channel weights.
        self.window = stride

    def forward(self, x):
        k, s = self.kernel, self.window
        assert not any(v % s for v in x.shape[-2:])
        return F.avg_pool2d(x, k, s, padding=(k - s) // 2, count_include_pad=False)


def set_overlap(model, width):
    for index, group in enumerate(block_groups(model)):
        scale = min(index, 8 - index)
        for block in group:
            block.sca[0] = SlidingMean(width >> scale, 32 >> scale)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(64, 96))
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
        "panel": args.panel,
        "rows": rows,
    }
    args.output.write_text(json.dumps(receipt, allow_nan=False) + "\n")
    print(args.width, args.panel, len(rows), flush=True)


if __name__ == "__main__":
    main()
