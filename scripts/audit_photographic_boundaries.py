"""Insert a held-out photo's texture on one side of a boundary and compare identical RAW sites outside."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from audit_spectral_leakage import run_model, scores
from fixed_qualitative import sha
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from demosaic.cfa import PATTERNS, color_indices
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.spectral_ca import build_spectral


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    assert sha(manifest) == cfg["manifest_sha256"]
    records = [
        r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val" and min(r["shape"][:2]) >= 256
    ]
    rng = np.random.default_rng(417930)
    chosen = rng.choice(len(records), 2 * args.count, replace=False)
    base_model, _, _ = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    models = {"Quality": base_model, **{w.stem: build_spectral(w)[0] for w in args.checkpoints}}

    def patch(record):
        path = manifest.parent / record["cache"]
        if sha(path) != record["cache_sha256"]:
            raise ValueError("Changed source image")
        a = np.load(path, mmap_mode="r")
        y, x = [int(rng.integers(0, n - 256 + 1)) for n in a.shape[:2]]
        rgb = np.array(a[y : y + 256, x : x + 256], dtype="f") / 65535
        return rgb, [x, y, 256, 256]

    rows = []
    examples = []
    with torch.inference_mode(), ieee_fp32():
        for i in range(args.count):
            left, right = [records[j] for j in chosen[2 * i : 2 * i + 2]]
            texture, lbox = patch(left)
            background, rbox = patch(right)
            y, x = np.indices((256, 256), dtype="f") - 128
            angle = rng.uniform(-0.70, 0.70)
            distance = x * np.cos(angle) + y * np.sin(angle)
            # Preserve the photograph's actual spatial structure. Normalize only exposure
            # and variation to independently sample both very weak and visible textures.
            detail = texture - gaussian_filter(texture, (5, 5, 0), mode="nearest")
            rms = np.sqrt(np.mean(detail**2))
            level = rng.uniform(0.006, 0.025)
            amplitude = level * rng.uniform(0.08, 0.26)
            detail = np.tanh(detail / max(3 * rms, 0.002)) * 3 * amplitude
            if i % 2:
                bg = level * (0.45 + 1.1 * background)
            else:
                bg = level * np.broadcast_to((1 + 0.002 * x - 0.001 * y)[:, :, None], texture.shape)
            gain = np.array([0.68, 1, 0.74], dtype="f")
            bg = bg * gain
            full = np.maximum(bg + detail * gain, 0)
            near = np.where(distance[:, :, None] < 0, full, bg)
            col = color_indices(tuple(PATTERNS)[i % 4])
            cfa = np.tile(col.numpy().reshape(2, 2), (128, 128))

            def expected(im, sites):
                return np.take_along_axis(
                    gaussian_filter(im, (0.85, 0.85, 0), radius=(4, 4, 0), mode="nearest"),
                    sites[:, :, None],
                    2,
                )[:, :, 0]

            shot, read = 0.0012, 3.2e-6
            c, d = expected(bg, cfa) / shot, expected(near, cfa) / shot
            both = np.minimum(c, d)
            common = rng.poisson(both) * shot + rng.normal(0, np.sqrt(read), both.shape)
            a = (common + rng.poisson(c - both) * shot).astype("f")
            b = (common + rng.poisson(d - both) * shot).astype("f")
            if not np.array_equal(a[distance >= 6], b[distance >= 6]):
                raise AssertionError("Different exterior measurements")
            continuation = full[:, :, 1] - bg[:, :, 1]
            data = (
                a,
                b,
                bg[:, :, 1],
                near[:, :, 1] - bg[:, :, 1],
                continuation,
                distance,
                col,
                shot,
                read,
            )
            outputs = {k: run_model(model, [a, b], col, shot, read) for k, model in models.items()}
            label = "photographic background" if i % 2 else "smooth background"
            rows.append(
                {
                    "source_id": left["id"],
                    "background_id": right["id"],
                    "source_xywh": lbox,
                    "background_xywh": rbox,
                    "source_sha256": left["cache_sha256"],
                    "background_sha256": right["cache_sha256"],
                    "kind": label,
                    "input_sha256": hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest(),
                    "metrics": {k: scores(v, data) for k, v in outputs.items()},
                }
            )
            if i in (0, 1, 2, 3):
                show = {
                    "Noisy CFA": b,
                    "Exact green": near[:, :, 1],
                    **{k: v[1] for k, v in outputs.items()},
                }
                examples.append(
                    (
                        label,
                        [
                            (
                                k,
                                np.uint8(
                                    255
                                    * np.clip(
                                        1.055 * (np.maximum(z[72:184, 78:190], 0) * 16) ** (1 / 2.4)
                                        - 0.055,
                                        0,
                                        1,
                                    )
                                ),
                            )
                            for k, z in show.items()
                        ],
                    )
                )
    summary = {}
    for kind in ("smooth background", "photographic background"):
        subset = [row for row in rows if row["kind"] == kind]
        summary[kind] = {}
        for key in models:
            summary[kind][key] = {}
            for zone in subset[0]["metrics"][key]:
                summary[kind][key][zone] = {}
                for metric in subset[0]["metrics"][key][zone]:
                    values = np.array([row["metrics"][key][zone][metric] for row in subset])
                    summary[kind][key][zone][metric] = {
                        "mean": float(values.mean()),
                        "p95_abs": float(np.quantile(abs(values), 0.95)),
                    }
    result = {
        "seed": 417930,
        "code_sha256": sha(Path(__file__)),
        "metric_source_sha256": sha(Path(__file__).with_name("audit_spectral_leakage.py")),
        "models": {
            "Quality": MODES["quality"].sha256,
            **{w.stem: sha(w) for w in args.checkpoints},
        },
        "noise": [0.0012, 3.2e-6],
        "roi_display_xywh": [78, 72, 112, 112],
        "display_ev": 4,
        "manifest_sha256": sha(manifest),
        "summary": summary,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    board = Image.new("RGB", (len(examples[0][1]) * 160, len(examples) * 148), "white")
    draw = ImageDraw.Draw(board)
    for i, (kind, panels) in enumerate(examples):
        for j, (model, pixels) in enumerate(panels):
            draw.text((160 * j, 148 * i), kind, fill="black")
            draw.text((160 * j, 148 * i + 13), model.replace("spectral-ca-", ""), fill="black")
            board.paste(Image.fromarray(pixels), (160 * j, 148 * i + 28))
    board.save(args.output.with_suffix(".png"))
    print(
        {
            g: {
                k: round(v["outside-6-12"]["counterfactual_highpass_dn16"]["mean"], 2)
                for k, v in a.items()
            }
            for g, a in summary.items()
        }
    )


if __name__ == "__main__":
    main()
