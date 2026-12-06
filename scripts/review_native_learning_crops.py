"""Two native crop rows at matched training progress, replayed from fixed photo inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from benchmark_sensor_backbones import CALIBRATION, ROOT, digest
from evaluate_packed_research import ARGUMENTS, CANONICAL, INDEX_SHA
from fixed_qualitative import display
from report_fixed_qualitative import board

from demosaic.cfa import malvar
from demosaic.inference import load_checkpoint
from demosaic.precision import ieee_fp32
from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.unified_inference import load_unified

CASES = {
    961: ("0c2fbb92330a2eb48a25f720b7f6ae434d10b029", "Arc du Carrousel"),
    2506: ("258a00e41ecaccb8a27c4b8893b9002dcb78327a", "Birmingham Moor Street"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", type=int)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--include-nafx", action="store_true")
    ap.add_argument("--run", action="append", help="Review each named training recipe at this update")
    ap.add_argument(
        "--family",
        choices=("nafx", "nafnet", "xrestormer"),
        help="Review an individual EMA as soon as it reaches the boundary",
    )
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 3))
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    if digest(CANONICAL) != INDEX_SHA or digest(cfg["manifest"]) != cfg["manifest_sha256"]:
        raise ValueError("Canonical observations or photo inventory changed")
    sources = {
        r["id"]: r
        for r in map(json.loads, Path(cfg["manifest"]).read_text().splitlines())
        if r["id"] in {identity for identity, _ in CASES.values()} and r["split"] == "val"
    }
    weights = {
        "Quality": (checkpoint_path("quality"), mode_digest("quality")),
        "Circular-pupil": (
            CALIBRATION,
            "037b600b2847bffae3ef5df0df3bc12f2a4eb6b3d67ddc0a246b2f5873c6ba4b",
        ),
    }
    families = [("xrestormer", "X-Restormer"), ("nafnet", "NAFNet")]
    if a.include_nafx or a.family == "nafx":
        families.append(("nafx", "NAF-X"))
    if a.family:
        families = [r for r in families if r[0] == a.family]
    if a.run:
        from report_native_learning_curves import LEARNERS

        if len(set(a.run)) != len(a.run) or set(a.run) - LEARNERS.keys():
            ap.error("Unrecognized learner")
        families = [(name, LEARNERS[name]) for name in a.run]
    for family, label in families:
        ck = ROOT / family / f"{family}-{a.step:06d}.safetensors"
        receipt = json.loads(ck.with_suffix(".json").read_text())
        if receipt["step"] != a.step or receipt["checkpoint"] != ck.name:
            raise ValueError(f"Incorrect stage binding for {family}")
        weights[label] = (ck, receipt["sha256"])
    rows, provenance = [], []
    records = {
        r["batch"]: r for r in json.loads(CANONICAL.read_text())["records"] if r["stage"] == "photo"
    }
    for batch_id, (identity, title) in CASES.items():
        record = records[batch_id]
        ctx, arrays = record["context"], record["arrays"]
        if digest(arrays["path"]) != arrays["sha256"]:
            raise ValueError("Canonical RAW observation changed")
        i = ctx["ids"].index(identity)
        with np.load(arrays["path"]) as items:
            b = {k: torch.from_numpy(items[k][i : i + 1]).to(a.device) for k in items.files}
        wb, matrix = (b[k][0].cpu() for k in ("wb", "matrix"))

        def native(t, wb=wb, matrix=matrix):
            return display(t[0, :, 64:192, 64:192].cpu(), wb, matrix, 0)

        noise = ctx["condition"]
        panels = [("Noisy · Malvar", native(malvar(b["packed"], b["colors"], b["wb"])))]
        with torch.inference_mode(), ieee_fp32():
            for label, (path, binding) in weights.items():
                if label == "Quality":
                    model = load_checkpoint(path, a.device, expected_sha256=binding)[0]
                else:
                    model = load_unified(path, binding, device=a.device)[0]
                model.set_noise(noise["shot"], noise["read"])
                panels.append((label, native(model(*(b[k] for k in ARGUMENTS)))))
                del model
        panels.append(("Exact target", native(b["target"])))
        rows.append((f"{title} · {noise['name']} · {ctx['pattern']} · 0 EV", panels))
        provenance.append(
            {
                "source_id": identity,
                "canonical_batch": batch_id,
                "item": i,
                "arrays_sha256": arrays["sha256"],
                "native_input_xywh": [64, 64, 128, 128],
                "source": {
                    k: sources[identity][k]
                    for k in (
                        "title",
                        "page_url",
                        "author",
                        "credit",
                        "attribution",
                        "license",
                        "license_url",
                    )
                },
                "clean_rgb": ctx["clean_RGB"],
                "noise": noise,
                "cfa": ctx["pattern"],
                "display_ev": 0,
                "white_balance": wb.tolist(),
                "camera_to_display": matrix.tolist(),
            }
        )
    a.directory.mkdir(parents=True, exist_ok=True)
    selected = "-vs-".join(a.run) if a.run else a.family
    suffix = f"{selected}-" if selected else ("with-nafx-" if a.include_nafx else "")
    name = f"photo-crops-{suffix}{a.step:06d}"
    png = a.directory / (name + ".png")
    board(png, rows)
    (a.directory / (name + ".json")).write_text(
        json.dumps(
            {
                "step": a.step,
                "canonical_sha256": INDEX_SHA,
                "photo_manifest_sha256": cfg["manifest_sha256"],
                "images": provenance,
                "png_sha256": digest(png),
                "checkpoints": {label: binding for label, (_, binding) in weights.items()},
                "policy": f"Individual complete 256px canonical observations, {a.device.upper()} IEEE FP32, shared sRGB rendering, no resize",
                "evaluator_sha256": digest(__file__),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
