"""Make private, source-bound RAW content review sheets and publish selected native targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_commons_dino_overlap import MODEL, REVISION
from build_commons_content_bank import BACKBONE
from corpus_v2_content import BANK, BANK_SHA, ROWS_SHA
from corpus_v2_native import OUT, put
from corpus_v2_queue import sha
from PIL import Image, ImageDraw
from profile_raw_kernel_inference import model_hash
from torch.nn import functional as F
from transformers import AutoModel

from demosaic.color import linear_to_srgb
from demosaic.io import orient


def gathered():
    records = []
    for path in sorted([*(OUT / "outcomes").glob("*.json"), *(OUT / "owner").glob("*.json")]):
        if path.name == "selection.json":
            continue
        r = json.loads(path.read_text())
        if r["status"] in ("prior-admission", "needs-content-review"):
            r.update(outcome_path=str(path), outcome_sha256=sha(path))
            records.append(r)
    if len({r["source"]["id"] for r in records}) != len(records):
        raise ValueError("Duplicate native identities")
    return records


def tensor(row):
    p = Path(row["cache"])
    m = row["metadata"]
    if sha(p) != row["cache_sha256"]:
        raise ValueError("Changed camera-linear target")
    a = orient(np.load(p, mmap_mode="r"), m["flip"])
    h, w = a.shape[:2]
    n = min(h, w)
    x = (w - n) // 2
    y = (h - n) // 2
    crop = torch.from_numpy(a[y : y + n, x : x + n].copy()).permute(2, 0, 1)
    reduced = F.interpolate(crop[None], size=(192, 192), mode="area")[0].permute(1, 2, 0)
    rgb = (reduced * torch.tensor(m["white_balance"])) @ torch.tensor(m["camera_to_srgb"]).T
    return linear_to_srgb(rgb.clamp(0, 1)).permute(2, 0, 1)


@torch.inference_mode()
def inspect(destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True, mode=0o700)
    torch.set_num_threads(1)
    all_rows = gathered()
    if sha(BANK / "input-rows.jsonl") != ROWS_SHA or sha(BANK / "unit-vectors-f32.npy") != BANK_SHA:
        raise ValueError("Unexpected protected content bank")
    with (BANK / "input-rows.jsonl").open() as f:
        anchors = list(map(json.loads, f))
    bank = torch.from_numpy(np.load(BANK / "unit-vectors-f32.npy"))
    model = (
        AutoModel.from_pretrained(
            MODEL, revision=REVISION, cache_dir=".cache/huggingface/hub", local_files_only=True
        )
        .eval()
        .float()
        .requires_grad_(False)
    )
    if model_hash(model) != BACKBONE:
        raise ValueError("Unexpected DINO weights")
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    vecs = []
    for j in range(0, len(all_rows), 8):
        batch = torch.stack([tensor(r) for r in all_rows[j : j + 8]])
        vecs.append(
            F.normalize(model(pixel_values=(batch - mean) / std).pooler_output.float(), dim=1)
        )
    matrix = torch.cat(vecs)
    similarities = matrix @ matrix.T
    similarities.fill_diagonal_(-2)
    new_scores, new_indices = similarities.max(1)
    scores, indices = (matrix @ bank.T).max(1)
    entries = []
    warnings = Path("/mnt/external/corpus-v2/native-production.log").read_text()
    for i, r in enumerate(all_rows):
        src = r["source"]
        nearest = anchors[int(indices[i])]
        entry = {
            "id": src["id"],
            "camera": r["camera"],
            "iso": r["iso"],
            "license": src["license"],
            "status": r["status"],
            "outcome": r["outcome_path"],
            "outcome_sha256": r["outcome_sha256"],
            "nearest": nearest["id"],
            "nearest_pool": nearest["pool"],
            "cosine": float(scores[i]),
            "nearest_cache": nearest["cache"],
            "native_neighbour": all_rows[int(new_indices[i])]["source"]["id"],
            "native_cosine": float(new_scores[i]),
            "preview": r["preview"],
            "preview_sha256": sha(r["preview"]),
            "decoder_warning": any(
                src["id"] in s and "corrupt" in s.lower() for s in warnings.splitlines()
            ),
        }
        entries.append(entry)
    # Private thumbnails stay on the workstation, including protected neighbours.
    for j in range(0, len(entries), 24):
        board = Image.new("RGB", (6 * 172, 4 * 164), (36, 36, 36))
        draw = ImageDraw.Draw(board)
        for i, e in enumerate(entries[j : j + 24]):
            with Image.open(e["preview"]) as im:
                im.thumbnail((170, 118))
                x = (i % 6) * 172
                y = (i // 6) * 164
                board.paste(im, (x, y))
            draw.text((x + 2, y + 119), f"{i + j:03d}  {e['id'][:7]}  ISO {e['iso']}", fill="white")
            draw.text((x + 2, y + 134), e["camera"][:26], fill="white")
            draw.text(
                (x + 2, y + 147),
                f"bank {e['cosine']:.2f}  group {e['native_cosine']:.2f}",
                fill="white",
            )
        board.save(destination / f"sheet-{j // 24 + 1:02d}.jpg", quality=94)
    put(destination / "index.json", entries)
    put(
        destination / "receipt.json",
        {
            "index_sha256": sha(destination / "index.json"),
            "model_hash": BACKBONE,
            "bank_sha256": BANK_SHA,
            "source_count": len(entries),
            "review_code_sha256": sha(__file__),
        },
    )


def publish(review, decisions):
    root = OUT / "release-v1"
    if root.exists():
        raise FileExistsError(root)
    ref = json.loads((review / "receipt.json").read_text())
    index = json.loads((review / "index.json").read_text())
    selected = json.loads(decisions.read_text())
    if (
        selected["index_sha256"] != ref["index_sha256"]
        or sha(review / "index.json") != ref["index_sha256"]
    ):
        raise ValueError("Review decisions refer to another index")
    accepted = set(selected["accepted"])
    if not accepted.issubset({e["id"] for e in index}) or not accepted:
        raise ValueError("Invalid RAW selection")
    rows = []
    for entry in index:
        if entry["id"] not in accepted:
            continue
        if entry["decoder_warning"] or sha(entry["outcome"]) != entry["outcome_sha256"]:
            raise ValueError("Invalid native source")
        r = json.loads(Path(entry["outcome"]).read_text())
        if sha(r["cache"]) != r["cache_sha256"]:
            raise ValueError("Native source cache changed")
        if r["hamming"] <= 6 or r["bin4_near_white_fraction"] > 0.001:
            raise ValueError("Native target failed holdout or clipping gate")
        rows.append(
            {
                "id": entry["id"],
                "split": "train",
                "source": r["source"],
                "camera": r["metadata"],
                "dtype": "float32",
                "color_space": "linear-camera-RGB",
                "bin_factor": 4,
                "shape": r["shape"],
                "cache": r["cache"],
                "cache_sha256": r["cache_sha256"],
                "sensor_clipped_fraction": r["sensor_clipped_fraction"],
                "wb_matrix_above_one_fraction": r["wb_matrix_above_one_fraction"],
            }
        )
    tmp = root.with_name(".release-v1")
    tmp.mkdir(mode=0o700, exist_ok=True)
    for label, subset in (
        ("public", [r for r in rows if r["source"]["license"] == "CC0"]),
        ("owner-private", [r for r in rows if r["source"]["license"] != "CC0"]),
    ):
        with (tmp / (label + ".jsonl")).open("w") as f:
            for r in subset:
                f.write(json.dumps(r, allow_nan=False) + "\n")
    put(
        tmp / "receipt.json",
        {
            "review_index": ref["index_sha256"],
            "decisions_sha256": sha(decisions),
            "sources": len(rows),
            "files": {p.name: sha(p) for p in tmp.glob("*.jsonl")},
        },
    )
    tmp.rename(root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("inspect", "publish"))
    ap.add_argument("review", type=Path)
    ap.add_argument("--decisions", type=Path)
    a = ap.parse_args()
    if not a.review.resolve().is_relative_to(OUT.resolve()):
        ap.error("Keep native intake local under the corpus-v2 raw directory")
    if a.action == "inspect":
        inspect(a.review)
    elif a.decisions:
        publish(a.review, a.decisions)
    else:
        ap.error("Specify the source-bound review decisions")
