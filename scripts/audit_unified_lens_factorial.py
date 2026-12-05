"""Factorial intervention on inferred CA and PSF using matched frozen input batches."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch, sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if sha(CANONICAL) != INDEX_SHA:
        raise ValueError("Canonical inventory differs")
    records = json.loads(CANONICAL.read_text())["records"]
    groups = defaultdict(list)
    for j, r in enumerate(records):
        if r["stage"] == "photo":
            key = r["context"]["condition"]["name"]
        else:
            key = r["context"]["ids"][0].split(":")[0]
            if key not in ("D60-2", "2pilesofplates"):
                continue
        groups[key].append(j)
    rng = np.random.default_rng(775831)
    chosen = {
        k: sorted(map(int, rng.choice(v, min(8, len(v)), replace=False))) for k, v in groups.items()
    }
    model, binding, _ = load_unified(a.checkpoint, sha(a.checkpoint))
    rows = []
    with torch.inference_mode(), ieee_fp32():
        for label, indices in chosen.items():
            for index in indices:
                r = records[index]
                if sha(r["arrays"]["path"]) != r["arrays"]["sha256"]:
                    raise ValueError("Input changed")
                entry = dict(group=label, index=index, input=r["arrays"]["sha256"], values={})
                for policy in ("blind", "flow zero", "blur zero", "both zero"):

                    def intervene(module, inputs, estimates, policy=policy):
                        flow, blur = estimates
                        return (
                            torch.zeros_like(flow)
                            if policy in ("flow zero", "both zero")
                            else flow,
                            torch.zeros_like(blur)
                            if policy in ("blur zero", "both zero")
                            else blur,
                        )

                    hook = model.lens.register_forward_hook(intervene)
                    try:
                        scored = _primary_batch(model, r)
                    finally:
                        hook.remove()
                    key = "srgb_psnr" if r["stage"] == "photo" else "sensor_psnr"
                    entry["values"][policy] = [p["metrics"][key] for p in scored]
                rows.append(entry)
    summary = {}
    for k in chosen:
        selected = [row for row in rows if row["group"] == k]
        summary[k] = {
            policy: float(
                np.mean([v for row in selected for v in row["values"][policy] if v is not None])
            )
            for policy in selected[0]["values"]
        }
    a.out.write_text(
        json.dumps(
            dict(
                checkpoint=binding,
                inventory=INDEX_SHA,
                evaluator=sha(__file__),
                scope="diagnostic matched individual observations; up to eight frozen batches per stratum",
                summary=summary,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
