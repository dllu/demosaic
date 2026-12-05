"""Replay an existing evaluation with one native sensor input changed at fixed weights."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from demosaic.noise_anchor import NoiseAnchor
from demosaic.unified_naf import SensorNAF
from fixed_qualitative import sha


def main():
    import audit_spectral_leakage as leakage
    import audit_spectral_nulls as nulls
    import monitor_native_sensor as subset

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("subset", "flat", "crossing"))
    p.add_argument("intervention", choices=("noise-anchor", "no-spectrum", "no-noisy-innovation", "green-consensus", "positive"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    evaluator, loader, argv = {
        "subset": (subset, "load_unified", [str(a.checkpoint), str(a.output)]),
        "flat": (nulls, "load_mode", [str(a.output), str(a.checkpoint)]),
        "crossing": (
            leakage,
            "load_candidate",
            [
                str(a.output),
                str(a.checkpoint),
                "--count",
                "96",
                "--seed",
                "912773",
                "--coupled",
                "--junction",
            ],
        ),
    }[a.panel]
    original = getattr(evaluator, loader)
    bound = sha(a.checkpoint)
    modified = []

    def load(*args, **kwargs):
        result = original(*args, **kwargs)
        model = result[0]
        if isinstance(model, SensorNAF):
            if a.intervention == "no-spectrum":
                if not model.use_spectrum:
                    raise ValueError("Input spectrum is already off")
                model.use_spectrum = False
            elif a.intervention in ("green-consensus", "positive"):
                model.color_gate = a.intervention
            elif a.intervention == "no-noisy-innovation":
                # The detector update still enforces exact ADC and censored white samples.
                # Only its stochastic, unsaturated measurement gain changes.
                def suppress_gain(module, inputs, output):
                    residual, confidence = output.chunk(2, dim=1)
                    return torch.cat((residual, torch.full_like(confidence, -40)), dim=1)

                getattr(model, "output", model.head).register_forward_hook(suppress_gain)
            else:
                if getattr(model, "noise_anchor", None) is not None:
                    raise ValueError("Input already uses the noise-conditioned anchor")
                model.noise_anchor = NoiseAnchor().to(next(model.parameters()).device)
            modified.append(type(model).__name__)
        return result

    with (
        patch.object(evaluator, loader, load),
        patch.object(sys, "argv", [evaluator.__file__, *argv]),
    ):
        evaluator.main()
    if len(modified) != 1:
        raise ValueError(f"Expected to intervene on one candidate, changed {modified}")
    report = json.loads(a.output.read_text())
    report["input_intervention"] = {
        "change": a.intervention,
        "architecture": modified[0],
        "weight_sha256": bound,
        "evaluator": sha(Path(evaluator.__file__)),
        "intervention_source": sha(Path(__file__)),
        "anchor_source": sha(Path("src/demosaic/noise_anchor.py")),
    }
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
