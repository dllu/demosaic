"""Make private, source-bound RAW content review sheets and publish selected native targets."""

import argparse
import json
import tempfile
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
    corrections = OUT / "default-crop-v2"
    corrected = json.loads((corrections / "receipt.json").read_text())["outcomes"]
    plan = json.loads((OUT / "selection.json").read_text())
    for folder, selection in (
        (OUT / "outcomes", plan["approved"] + plan["new"]),
        (OUT / "owner", json.loads((OUT / "owner/selection.json").read_text())),
    ):
        if any(not (folder / (r["id"] + ".json")).is_file() for r in selection):
            raise ValueError("RAW acquisition and decoding must finish before visual selection")
    records = []
    for path in sorted([*(OUT / "outcomes").glob("*.json"), *(OUT / "owner").glob("*.json")]):
        if path.name == "selection.json":
            continue
        r = json.loads(path.read_text())
        if path.stem in corrected:
            marker = corrections / "outcomes" / path.name
            amended = json.loads(marker.read_text())
            if sha(marker) != corrected[path.stem] or amended["parent_sha256"] != sha(path):
                raise ValueError("Default-crop evidence differs")
            if amended["status"] != "unchanged":
                r = amended
                path = marker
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


def native_patches(row):
    m = row["metadata"]
    a = orient(np.load(row["cache"], mmap_mode="r"), m["flip"])
    h, w = a.shape[:2]
    width, height = 84, 100
    wb = np.asarray(m["white_balance"], dtype=np.float32)
    matrix = np.asarray(m["camera_to_srgb"], dtype=np.float32)
    patches = []
    for y in np.linspace(0, h - height, 5, dtype=int):
        for x in np.linspace(0, w - width, 5, dtype=int):
            display = linear_to_srgb(
                ((a[y : y + height, x : x + width] * wb) @ matrix.T).clip(0, 1)
            )
            luma = display @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            gradient = float(
                np.abs(np.diff(luma, axis=0)).mean() + np.abs(np.diff(luma, axis=1)).mean()
            )
            clipped = float(np.mean((luma <= 0.015) | (luma >= 0.985)))
            pixels = Image.fromarray(np.rint(display * 255).astype(np.uint8))
            patches.append((gradient, clipped, [int(x), int(y), width, height], pixels))
    usable = [p for p in patches if p[1] < 0.15] or patches
    flat, detail = min(usable, key=lambda p: p[0]), max(usable, key=lambda p: p[0])
    return [flat[2], detail[2]], [flat[3], detail[3]]


@torch.inference_mode()
def inspect(destination):
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".native-review-") as work:
        # Rename an inner directory so temporary-directory cleanup is safe after publication.
        tmp = Path(work) / "review"
        tmp.mkdir(mode=0o700)
        render_review(tmp)
        tmp.rename(destination)


def render_review(destination):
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
    if matrix.shape != (len(all_rows), 768) or not torch.isfinite(matrix).all():
        raise ValueError("Invalid native content embeddings")
    similarities = matrix @ matrix.T
    similarities.fill_diagonal_(-2)
    new_scores, new_indices = similarities.max(1)
    retrieval = matrix @ bank.T
    scores, indices = retrieval.max(1)
    held_indices = [i for i, a in enumerate(anchors) if a["pool"] != "native150"]
    held_scores, held_pos = retrieval[:, held_indices].max(1)
    entries = []
    warning_lines = [
        line
        for p in (
            OUT.parent / "native-production.log",
            OUT.parent / "owner-production.log",
            OUT / "default-crop.log",
        )
        if p.exists()
        for line in p.read_text().splitlines()
        if "corrupt" in line.lower()
    ]
    for i, r in enumerate(all_rows):
        src = r["source"]
        nearest = anchors[int(indices[i])]
        held = anchors[held_indices[int(held_pos[i])]]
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
            "held_id": held["id"],
            "held_pool": held["pool"],
            "held_cosine": float(held_scores[i]),
            "held_cache": held["cache"],
            "held_cache_sha256": held["cache_sha256"],
            "native_neighbour": all_rows[int(new_indices[i])]["source"]["id"],
            "native_cosine": float(new_scores[i]),
            "similar_native_sources": {
                all_rows[j]["source"]["id"]: float(similarities[i, j])
                for j in torch.where(similarities[i] >= 0.92)[0].tolist()
            },
            "preview": r["preview"],
            "preview_sha256": sha(r["preview"]),
            "decoder_warning": any(
                src["id"] in line or src["path"] in line for line in warning_lines
            ),
        }
        entries.append(entry)
    # Private thumbnails stay on the workstation, including protected neighbours.
    for j in range(0, len(entries), 24):
        board = Image.new("RGB", (6 * 172, 4 * 164), (36, 36, 36))
        draw = ImageDraw.Draw(board)
        crops = Image.new("RGB", (6 * 172, 4 * 123), (36, 36, 36))
        caption = ImageDraw.Draw(crops)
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
                f"held {e['held_cosine']:.2f}  group {e['native_cosine']:.2f}",
                fill="white",
            )
            e["binned_rois_flat_detail"], tiles = native_patches(all_rows[j + i])
            cx, cy = (i % 6) * 172, (i // 6) * 123
            for k, tile in enumerate(tiles):
                crops.paste(tile, (cx + k * 84, cy))
            caption.text((cx + 2, cy + 101), f"{j + i:03d} {e['id'][:8]}", fill="white")
        board.save(destination / f"sheet-{j // 24 + 1:02d}.jpg", quality=94)
        crops.save(destination / f"native-crops-{j // 24 + 1:02d}.png")
    high = [
        (i, e)
        for i, e in enumerate(entries)
        if e["held_cosine"] >= 0.86 or e["native_cosine"] >= 0.92
    ]
    by_id = {e["id"]: e for e in entries}
    for j in range(0, len(high), 10):
        board = Image.new("RGB", (6 * 145, 5 * 143), (36, 36, 36))
        draw = ImageDraw.Draw(board)
        for n, (idx, e) in enumerate(high[j : j + 10]):
            x, y = (n % 2) * 435, (n // 2) * 143
            other = by_id[e["native_neighbour"]]
            if sha(e["held_cache"]) != e["held_cache_sha256"]:
                raise ValueError("Held-out preview source changed")
            a = np.load(e["held_cache"], mmap_mode="r")
            h, w = a.shape[:2]
            scale = max(h / 110, w / 142, 1)
            channels = [
                np.asarray(
                    Image.fromarray(a[..., k].astype(np.float32) / 65535).resize(
                        (max(1, round(w / scale)), max(1, round(h / scale))), Image.Resampling.BOX
                    )
                )
                for k in range(3)
            ]
            img = Image.fromarray(
                np.rint(linear_to_srgb(np.stack(channels, axis=-1)).clip(0, 1) * 255).astype(
                    np.uint8
                )
            )
            with Image.open(e["preview"]) as sample, Image.open(other["preview"]) as neighbour:
                for k, im in enumerate((sample, img, neighbour)):
                    im.thumbnail((142, 110))
                    board.paste(im, (x + 145 * k, y))
            draw.text(
                (x, y + 111),
                f"{idx:03d} {e['id'][:8]}   held {e['held_cosine']:.2f}   native {e['native_cosine']:.2f}",
                fill="white",
            )
        board.save(destination / f"neighbours-{j // 10 + 1:02d}.jpg", quality=94)
    put(destination / "index.json", entries)
    put(
        destination / "receipt.json",
        {
            "index_sha256": sha(destination / "index.json"),
            "model_hash": BACKBONE,
            "bank_sha256": BANK_SHA,
            "source_count": len(entries),
            "nearest_neighbour_triples": len(high),
            "native_crop_policy": "Paired 84x100 unscaled binned patches, flat/detail, drawn from a 5x5 grid in display orientation, matched camera WB/matrix and 0 EV sRGB.",
            "subjects_sha256": {
                p.name: sha(p)
                for p in sorted(destination.iterdir())
                if p.suffix in (".jpg", ".png")
            },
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
    withheld = set(selected["withheld"])
    if accepted & withheld or accepted | withheld != {e["id"] for e in index} or not accepted:
        raise ValueError("Invalid RAW selection")
    if any(sha(review / name) != digest for name, digest in ref["subjects_sha256"].items()):
        raise ValueError("Altered visual review board")
    rows = []
    for entry in index:
        if entry["id"] not in accepted:
            continue
        if entry["decoder_warning"] or sha(entry["outcome"]) != entry["outcome_sha256"]:
            raise ValueError("Invalid native source")
        if entry["held_cosine"] >= 0.94:
            raise ValueError("High similarity to held-out content")
        if any(s >= 0.98 and k in accepted for k, s in entry["similar_native_sources"].items()):
            raise ValueError("Near-identical native views selected together")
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
                "sensor_roi_xywh_before_bin": r.get("sensor_roi_xywh"),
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
            "reviewed_candidates": len(index),
            "visual_withholds": len(withheld),
            "grants": {
                "owner_permission_sha256": sha("PROMPT.md"),
                "cc0_catalog_sha256": sha(OUT / "catalog.json"),
            },
            "default_crop_receipt_sha256": sha(OUT / "default-crop-v2/receipt.json"),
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
