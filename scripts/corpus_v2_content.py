"""Check prepared photos against the historical DINO bank and cache embeddings for sampling."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from audit_commons_dino_overlap import MODEL, REVISION, image_tensor
from build_commons_content_bank import BACKBONE
from corpus_v2_queue import ROOT, database, lock, sha
from profile_raw_kernel_inference import model_hash
from torch.nn import functional as F
from transformers import AutoModel

BANK = Path("/mnt/external/demosaic/commons-post4000-content-bank-20261022-v2")
BANK_SHA = "3081377139836266d6dc5a32f56adda2104c6fe82d51eed7a1e6e01e6547f156"
ROWS_SHA = "5789ffb274e8d4fa8f62e135cce3532edd3666c8ef59768ef52114ed8b945bf4"


@torch.inference_mode()
def screen():
    db = database(ROOT)
    db.execute("""create table if not exists content (
        id text primary key, cache_sha256 text not null, vector blob not null,
        neighbour text not null, neighbour_pool text not null, cosine real not null,
        same_author integer not null, withheld integer not null)""")
    path = BANK / "unit-vectors-f32.npy"
    index = BANK / "input-rows.jsonl"
    if sha(path) != BANK_SHA or sha(index) != ROWS_SHA:
        raise ValueError("Historical content bank changed")
    vectors = torch.from_numpy(np.load(path))
    with index.open() as f:
        anchors = list(map(json.loads, f))
    if vectors.shape != (len(anchors), 768):
        raise ValueError("Invalid content bank shape")
    torch.set_num_threads(1)
    model = (
        AutoModel.from_pretrained(
            MODEL, revision=REVISION, cache_dir=".cache/huggingface/hub", local_files_only=True
        )
        .eval()
        .float()
        .requires_grad_(False)
    )
    if model_hash(model) != BACKBONE:
        raise ValueError("Source review backbone changed")
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    recipe = json.dumps(
        {
            "revision": REVISION,
            "model_hash": BACKBONE,
            "bank_sha256": BANK_SHA,
            "anchor_index_sha256": ROWS_SHA,
            "code_sha256": sha(__file__),
            "preprocess_sha256": sha(Path(image_tensor.__code__.co_filename)),
        },
        sort_keys=True,
    )
    old = db.execute("select value from settings where key='content'").fetchone()
    if old and old[0] != recipe:
        raise ValueError("Content recipe changed")
    db.execute("insert or ignore into settings values ('content',?)", (recipe,))
    db.commit()
    processed = 0
    while True:
        rows = db.execute("""select jobs.id,author,outcome from jobs
            where jobs.state='prepared' and not exists (select 1 from content where content.id=jobs.id)
            order by jobs.id limit 8""").fetchall()
        if not rows:
            if not db.execute(
                "select 1 from jobs where state in ('pending','local','ready') limit 1"
            ).fetchone():
                break
            time.sleep(5)
            continue
        resources = [{**json.loads(r["outcome"]), "id": r["id"]} for r in rows]
        batch = torch.stack([image_tensor(r) for r in resources])
        encoded = F.normalize(model(pixel_values=(batch - mean) / std).pooler_output.float(), dim=1)
        if not torch.isfinite(encoded).all() or encoded.shape != (len(rows), 768):
            raise ValueError("Invalid content embedding")
        scores, indices = (encoded @ vectors.T).max(dim=1)
        for row, cache, vec, cosine, index in zip(
            rows, resources, encoded.numpy(), scores.tolist(), indices.tolist(), strict=True
        ):
            neighbour = anchors[index]
            same = bool(
                row["author"]
                and row["author"] == " ".join((neighbour.get("author") or "").casefold().split())
            )
            # Withhold extreme similarities for independent identity review. Cosine is
            # retrieval evidence, not proof that photographs depict the same scene.
            db.execute(
                "insert into content values (?,?,?,?,?,?,?,?)",
                (
                    row["id"],
                    cache["cache_sha256"],
                    vec.astype("<f4").tobytes(),
                    neighbour["id"],
                    neighbour["pool"],
                    cosine,
                    same,
                    cosine >= 0.94 or (same and cosine >= 0.86),
                ),
            )
        db.commit()
        processed += len(rows)
        if processed // 100 != (processed - len(rows)) // 100:
            print(processed, "embeddings", flush=True)


if __name__ == "__main__":
    with lock(ROOT / "content.lock"):
        screen()
