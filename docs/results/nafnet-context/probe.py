"""CPU-only context ablation at frozen Envelope weights, with no training or export changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_spectral_leakage import observation, scores
from benchmark_sensor_backbones import ROOT, digest
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch
from preview_native_backbone import selected_records

from demosaic.cfa import pack
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified

ARMS = {"fine": [64, 64, 64, 128, 128], "deep": [128, 128, 128, 64, 64]}
SOURCE = Path("docs/results/nafnet-pilots/pooling-probe.json")


def wires(model, control):
    rows = []
    for case in control["wires_rows"]:
        data = observation(case["seed"], coupled=True, junction=True)
        a, b, _, _, _, _, colors, shot, read, kind = data
        assert case["case"] == kind
        x = pack(torch.as_tensor(np.stack([a, b]))[:, None])
        model.set_noise(shot, read)
        green = model(
            x,
            x.clamp_min(0) * shot + read,
            colors[None].expand(2, -1),
            x.new_tensor([[1.6, 1, 1.85]]).expand(2, -1),
            torch.eye(3)[None].expand(2, -1, -1),
        )[:, 1].numpy()
        rows.append({"seed": case["seed"], "scores": scores(green, data)})
    return rows


def photos(model, control):
    assert digest(CANONICAL) == INDEX_SHA
    rows = []
    for entry in selected_records(json.loads(CANONICAL.read_text())["records"]):
        if entry["stage"] == "photo":
            assert digest(entry["arrays"]["path"]) == entry["arrays"]["sha256"]
            for r in _primary_batch(model, entry, device="cpu"):
                row = {k: r[k] for k in ("condition", "id", "input_sha256", "pattern")}
                assert all(control["photo_rows"][len(rows)][k] == v for k, v in row.items())
                rows.append({**row, "db": r["metrics"]["srgb_psnr"]})
    assert len(rows) == 112
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("panel", choices=["wires", "photos"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    control = json.loads(SOURCE.read_text())
    for file, sha in control["sources_sha256"].items():
        assert digest(Path(file)) == sha
    ck = ROOT / "nafnet-envelope/nafnet-envelope-012000.safetensors"
    model, binding, _ = load_unified(ck, control["checkpoint_sha256"], device="cpu")
    model.set_pool_windows(ARMS[args.arm])
    with torch.inference_mode(), ieee_fp32():
        rows = (photos if args.panel == "photos" else wires)(model, control)
    receipt = {
        "source": digest(SOURCE),
        "checkpoint": binding["loaded_sha256"],
        "windows": ARMS[args.arm],
        "script": digest(Path(__file__)),
        "panel": args.panel,
        "rows": rows,
    }
    args.output.write_text(json.dumps(receipt, allow_nan=False) + "\n")
    print(args.arm, args.panel, len(rows), flush=True)


if __name__ == "__main__":
    main()
