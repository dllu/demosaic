"""Bind a stratified set of original-scale quality crops to their six gate measurements."""

import argparse
import collections
import hashlib
import io
import json
import random
import tempfile
from pathlib import Path

from corpus_v2_queue import ROOT, database, sha
from PIL import Image, ImageDraw


def stratum(row):
    meta, out = row["metadata"], row["outcome"]
    return (
        meta.get("source_pool", "Commons QI"),
        meta["mime_type"],
        out["bits"],
        tuple(out["hard"]),
        tuple(out["soft"]),
        out.get("exif", {}).get("iso") is None,
    )


def choose(root, db, kind, count):
    groups = collections.defaultdict(list)
    for p in sorted((root / "review" / kind).glob("*.png")):
        row = db.execute("select metadata,outcome from jobs where id=?", (p.stem,)).fetchone()
        if row is None or row["outcome"] is None:
            continue
        data = {
            "id": p.stem,
            "panel": str(p),
            "metadata": json.loads(row["metadata"]),
            "outcome": json.loads(row["outcome"]),
        }
        out = data["outcome"]
        actual = "reject" if out.get("hard") else "borderline" if out.get("soft") else "accept"
        if "review_roi" in out and actual == kind:
            groups[stratum(data)].append(data)
    rng = random.Random(20261207)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups, key=str)
    rng.shuffle(keys)
    selected = []
    while len(selected) < count:
        before = len(selected)
        for key in keys:
            if groups[key] and len(selected) < count:
                while groups[key]:
                    row = groups[key].pop()
                    try:
                        row["panel_bytes"] = Path(row["panel"]).read_bytes()
                    except FileNotFoundError:
                        # The running preparer may replace a reservoir member.
                        continue
                    selected.append(row)
                    break
        if before == len(selected):
            raise ValueError(f"Only {len(selected)} reviewed {kind} tiles available")
    return selected


def render(root, destination, count):
    if destination.exists():
        raise FileExistsError(destination)
    db = database(root)
    selections = {k: choose(root, db, k, count) for k in ("accept", "borderline", "reject")}
    temporary = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".review-"))
    rows = []
    for kind, picks in selections.items():
        for start in range(0, len(picks), 10):
            board = Image.new("RGB", (960, 4 * 205), (36, 36, 36))
            draw = ImageDraw.Draw(board)
            for i, row in enumerate(picks[start : start + 10]):
                with Image.open(io.BytesIO(row["panel_bytes"])) as tile:
                    if tile.size != (320, 160):
                        raise ValueError("Native inspection panel changed")
                    x = i % 3 * 320
                    y = i // 3 * 205
                    board.paste(tile, (x, y))
                meta, out = row["metadata"], row["outcome"]
                flags = out["hard"] + out["soft"]
                draw.text(
                    (x + 3, y + 162),
                    row["id"][:10]
                    + "   ISO "
                    + str(out["exif"]["iso"])
                    + "   "
                    + str(meta.get("source_pool", "Commons QI")),
                    fill="white",
                )
                draw.text((x + 3, y + 178), ", ".join(flags)[:55], fill="white")
                rows.append(
                    {
                        "id": row["id"],
                        "stratum": kind,
                        "board": f"{kind}-{start // 10 + 1}.png",
                        "xy": [x, y],
                        "original_native_roi": out["review_roi"],
                        "title": meta["title"],
                        "author": meta["author"],
                        "page_url": meta["page_url"],
                        "license": meta["license"],
                        "license_url": meta["license_url"],
                        "native_panel_sha256": hashlib.sha256(row["panel_bytes"]).hexdigest(),
                        "gates": out["metrics"],
                        "iso": out["exif"]["iso"],
                        "bytes_per_pixel": out["bytes_per_pixel"],
                        "flags": flags,
                        "source_sha256": out["source_sha256"],
                    }
                )
            board.save(temporary / f"{kind}-{start // 10 + 1}.png")
    (temporary / "rows.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    receipt = {
        "scope": "Original-resolution 160px center crops (right) and context thumbnails (left). Production recipe.",
        "per_stratum": count,
        "files": {p.name: sha(p) for p in sorted(temporary.iterdir())},
    }
    (temporary / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.rename(destination)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="technical-review-150")
    ap.add_argument("--per-stratum", type=int, default=50)
    args = ap.parse_args()
    if not args.label.replace("-", "").isalnum() or args.per_stratum < 1:
        ap.error("Invalid label or count")
    render(ROOT, ROOT / "audit" / args.label, args.per_stratum)
