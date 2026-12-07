"""Prepare a date-stratified local shortlist from the owner's authorized RAW archive."""

import collections
import hashlib
import json
import os
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

from corpus_v2_holdouts import Holdouts
from corpus_v2_native import BASE, OUT, make, put
from corpus_v2_queue import ROOT, lock, sha
from prepare_personal_raw_quarantine import PERSONAL_ROOTS

MODELS = {"GFX100S", "GFX50R", "LEICAQ2", "ILCE7RM2"}
SOURCE_NAME = re.compile(
    r"^(20\d\d-\d\d-\d\d)-\d\d-\d\d-\d\d_[^/]+_([a-f0-9]{40})\.(raf|arw|dng)$", re.IGNORECASE
)


def shortlist():
    excluded = set()
    for filename in (
        "gfx-qualitative-20231231",
        "gfx-green-mesh-20231231",
        "fixed-qualitative",
        "real-camera-qualitative",
    ):
        for s in re.findall(
            r"(20\d\d-\d\d-\d\d)-\d\d-\d\d-\d\d", Path(f"configs/{filename}.json").read_text()
        ):
            excluded.update(str(date.fromisoformat(s) + timedelta(days=i)) for i in range(-7, 8))
    prior = json.loads(BASE.read_text())["rows"]
    excluded.update(
        Path(r["source"]["original_path"]).name[:10]
        for r in prior
        if "original_path" in r["source"]
    )
    by_day = collections.defaultdict(list)
    for root in PERSONAL_ROOTS:
        names = set(os.listdir(root))
        for name in names:
            m = SOURCE_NAME.fullmatch(name)
            if not m or m[1] in excluded:
                continue
            edited = name + ".xmp" in names
            if not edited and not (m[3].casefold() == "dng" and re.search("_L[0-9]", name)):
                continue
            by_day[m[1]].append((not edited, m[2], str(root / name)))
    days = sorted(by_day, key=lambda d: hashlib.sha256(("owner-20261207/" + d).encode()).digest())
    selected = collections.Counter()
    items = []
    for day in days:
        paths = [v[2] for v in sorted(by_day[day])[:3]]
        result = subprocess.run(
            ["exiftool", "-j", "-n", "-Model", "-ISO", "-DateTimeOriginal", *paths],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        for meta in json.loads(result.stdout):
            camera = re.sub(r"[^A-Z0-9]", "", str(meta.get("Model", "")).upper())
            if camera not in MODELS or selected[camera] >= 32:
                continue
            if (
                not 0 < (meta.get("ISO") or 0) <= 125
                or meta.get("DateTimeOriginal", "")[:10].replace(":", "-") != day
            ):
                continue
            src = Path(meta["SourceFile"])
            with src.open("rb") as f:
                actual = hashlib.file_digest(f, "sha1").hexdigest()
            if actual != SOURCE_NAME.fullmatch(src.name)[2]:
                raise ValueError("Owner import hash differs")
            selected[camera] += 1
            items.append(
                {
                    "id": sha(src),
                    "path": str(src),
                    "url": None,
                    "license": "Owner-authorized private training",
                    "grant": "PROMPT.md",
                    "camera": camera,
                    "day": day,
                    "previously_approved": False,
                }
            )
            break
        if all(selected[m] >= 32 for m in MODELS):
            break
    return items


def run():
    os.umask(0o077)
    work = OUT / "owner"
    work.mkdir(exist_ok=True)
    marker = work / "selection.json"
    if not marker.exists():
        put(marker, shortlist())
    bank = Holdouts(ROOT / "holdouts.json")
    for i, entry in enumerate(json.loads(marker.read_text())):
        outcome = work / (entry["id"] + ".json")
        if outcome.exists():
            continue
        try:
            result = make(entry, Path(entry["path"]), bank)
        except ValueError as exc:
            result = {"status": "source-or-decode-error", "reason": str(exc)}
        put(outcome, {"source": entry, **result})
        if i % 10 == 0:
            print(i, result["status"], flush=True)


if __name__ == "__main__":
    with lock(ROOT / "owner.lock"):
        run()
