"""Intervene on estimated CA and PSF at fixed weights on the canonical photo and camera inputs."""

import argparse
import json
from pathlib import Path

import torch

from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from evaluate_packed_research import primary, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    digest = sha(a.checkpoint)
    net, _, _ = load_unified(a.checkpoint, digest)

    # Keep missing-metadata flags and all noise and color features identical.
    def zero_optics(module, inputs, estimated):
        return tuple(torch.zeros_like(t) for t in estimated)

    net.lens.register_forward_hook(zero_optics)
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), ieee_fp32():
        report = primary(net, a.out)
    report.update(
        checkpoint=digest,
        evaluator=sha(__file__),
        intervention="Force inferred flow and blur to zero with missing-prior flags unchanged",
    )
    (a.out / "primary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
