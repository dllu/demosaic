"""Build a separate camera-linear float target bank from approved and candidate RAWs."""

import dataclasses
import json
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import rawpy
import requests
from corpus_v2_holdouts import Holdouts, display_thumbnail
from corpus_v2_queue import ROOT, lock, sha
from fetch_public_raw import CC0, Links
from PIL import Image
from prepare_public_raw_quarantine import protected_hashes, protected_identity

from demosaic.io import orient, read_raw
from demosaic.raw_clean import bin_bayer

BASE = Path("/mnt/external/demosaic/native-public-private-extension-v3/bin4/manifest.json")
OUT = ROOT / "raw"


def put(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def selection():
    base = json.loads(BASE.read_text())
    denied, protected = protected_hashes()
    for receipt in json.loads(base["public_raw_admission"]["payload"])["quarantine_manifests"]:
        p = Path(receipt["path"])
        if sha(p) != receipt["sha256"]:
            raise ValueError("Changed public quarantine")
        rows = json.loads(p.read_text())
        denied.update(r["source"]["sha256"] for r in rows["rows"] + rows["rejected"])
    approved = []
    cameras = set()
    for row in base["rows"]:
        src = row["source"]
        if "personal_admission_sha256" in row:
            if row["personal_admission_sha256"] != base["personal_raw_admission"]["sha256"]:
                raise ValueError("Wrong owner admission")
            license_name = "Owner-authorized private training"
            grant = row["permission"]
        elif "public_admission_sha256" in row:
            if (
                row["public_admission_sha256"] != base["public_raw_admission"]["sha256"]
                or src["license_url"] != CC0
            ):
                raise ValueError("Wrong CC0 admission")
            license_name = "CC0"
            grant = src["license_url"]
        else:
            continue
        approved.append(
            {
                "id": row["id"],
                "path": src["path"],
                "url": src.get("url"),
                "license": license_name,
                "grant": grant,
                "parent": row["scene"],
                "previously_approved": True,
            }
        )
        cameras.add(str(row["raw_metadata"]["camera"]).casefold())
    catalog = json.loads((OUT / "catalog.json").read_text())["data"]
    options = {}
    for row in catalog:
        if Links(row[5]).hrefs != [CC0] or not 12 <= float(row[3] or 0) <= 120:
            continue
        links = Links(row[7])
        if len(links.checksums) != 1 or len(links.hrefs) != 1:
            continue
        url = links.hrefs[0]
        if urlsplit(url).hostname != "raw.pixls.us" or urlsplit(url).scheme != "https":
            continue
        key = links.checksums[0]
        camera = row[1].casefold()
        if key in denied or camera in cameras or protected_identity(row[0] + row[1], row[:5]):
            continue
        if re.search(
            r"sraw|mraw|pixel.?shift|high.?res.?shot|monochrom|downsampled", row[2], re.IGNORECASE
        ):
            continue
        suffix = Path(urlsplit(url).path).suffix.lower()
        if suffix not in (".nef", ".arw", ".dng", ".cr2", ".cr3", ".raf", ".orf", ".rw2", ".pef"):
            continue
        entry = {
            "id": key,
            "url": url,
            "path": str(OUT / "originals" / (key + suffix)),
            "license": "CC0",
            "grant": CC0,
            "previously_approved": False,
            "camera": row[:2],
            "catalog_row": row,
        }
        camera = (row[0].casefold(), camera)
        options.setdefault(camera, []).append(entry)
    # Alternate compression/aspect modes of the same camera often show the very
    # same scene. Start with a single deterministically selected full-size file.
    new = [min(v, key=lambda r: (-r["catalog_row"][3], r["id"])) for v in options.values()]
    return {
        "base": str(BASE),
        "base_sha256": sha(BASE),
        "catalog_sha256": sha(OUT / "catalog.json"),
        "protected": protected,
        "approved": approved,
        "new": sorted(new, key=lambda r: r["id"]),
    }


def download(session, entry):
    target = Path(entry["path"])
    if target.exists():
        return target
    if entry["previously_approved"]:
        raise FileNotFoundError(target)
    target.parent.mkdir(exist_ok=True)
    for attempt in range(4):
        try:
            with session.get(entry["url"], stream=True, timeout=(15, 120)) as reply:
                reply.raise_for_status()
                tmp = target.with_suffix(".partial")
                with tmp.open("wb") as f:
                    for block in reply.iter_content(2**20):
                        f.write(block)
                        if f.tell() > 512 * 2**20:
                            raise ValueError("Unexpectedly large original")
                if sha(tmp) != entry["id"]:
                    raise ValueError("Publisher SHA256 differs")
                tmp.replace(target)
                return target
        except requests.RequestException as exc:
            if attempt == 3 or (
                exc.response is not None
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code != 429
            ):
                raise
            time.sleep(
                max(
                    2 ** (attempt + 1),
                    int(reply.headers.get("Retry-After", 0))
                    if exc.response is not None
                    and str(reply.headers.get("Retry-After", "")).isdigit()
                    else 0,
                )
            )


def make(entry, path, bank, *, output=OUT, sensor_roi=None):
    if sha(path) != entry["id"]:
        raise ValueError("Original SHA256 differs")
    raw, meta = read_raw(path)
    if not meta.iso or meta.iso > 200 or protected_identity(meta.camera, dataclasses.asdict(meta)):
        return {"status": "excluded", "reason": "ISO or protected camera family", "iso": meta.iso}
    if sensor_roi is not None:
        x, y, w, h = sensor_roi
        if (
            x % 4
            or y % 4
            or w % 4
            or h % 4
            or min(x, y) < 0
            or min(w, h) <= 0
            or y + h > raw.shape[0]
            or x + w > raw.shape[1]
        ):
            raise ValueError("Invalid phase-aligned camera crop")
        raw = raw[y : y + h, x : x + w]
    if min(raw.shape) // 4 - 2 < 512:
        return {"status": "excluded", "reason": "small Bayer grid"}
    rgb = bin_bayer(raw, meta.pattern, factor=4)
    wb = np.array(meta.white_balance, dtype=np.float32)
    matrix = np.array(meta.camera_to_srgb, dtype=np.float32)
    # Maintain camera-linear values in the actual target. WB/matrix is only a
    # preview transform; the sensor white code is a physical clipping boundary.
    rendered = orient((rgb * wb) @ matrix.T, meta.flip)
    if not np.isfinite(rendered).all():
        return {"status": "excluded", "reason": "invalid colors"}
    screen = np.rint(np.clip(rendered, 0, 1) * 65535).astype(np.uint16)
    nearest, distance = bank.match(display_thumbnail(screen))
    clipped = float((raw >= 1).mean())
    native_near_white = float((rgb.max(axis=-1) >= 65500 / 65535).mean())
    record = {
        "iso": meta.iso,
        "camera": meta.camera,
        "source_sha256": entry["id"],
        "sensor_clipped_fraction": clipped,
        "bin4_near_white_fraction": native_near_white,
        "source_below_black_fraction": float((raw < 0).mean()),
        "wb_matrix_above_one_fraction": float((rendered.max(axis=-1) > 1).mean()),
        "nearest_heldout": nearest,
        "hamming": distance,
        "metadata": dataclasses.asdict(meta),
        "shape": list(rgb.shape),
    }
    if distance <= 6 or native_near_white > 0.001:
        return {**record, "status": "excluded", "reason": "held-out match or camera clipping"}
    cache = output / "camera-linear" / (entry["id"] + ".npy")
    cache.parent.mkdir(exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, rgb, allow_pickle=False)
    tmp.replace(cache)
    # Previews of authorized private sources are kept on this workstation.
    preview = output / "previews" / (entry["id"] + ".jpg")
    preview.parent.mkdir(exist_ok=True)
    image = Image.fromarray(
        np.uint8(
            np.clip(
                np.where(
                    rendered <= 0.0031308,
                    12.92 * rendered,
                    1.055 * np.maximum(rendered, 0) ** (1 / 2.4) - 0.055,
                )
                * 255,
                0,
                255,
            )
        )
    )
    image.thumbnail((320, 240))
    image.save(preview, quality=92)
    return {
        **record,
        "status": "prior-admission" if entry["previously_approved"] else "needs-content-review",
        "cache": str(cache),
        "cache_sha256": sha(cache),
        "preview": str(preview),
        "dtype": "float32",
        "color_space": "linear-camera-RGB",
        "bin_factor": 4,
    }


def run():
    plan = selection()
    plan_path = OUT / "selection.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError("Changed RAW selection")
    put(plan_path, plan)
    outcomes = OUT / "outcomes"
    outcomes.mkdir(exist_ok=True)
    bank = Holdouts(ROOT / "holdouts.json")
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "dllu-demosaic-corpus/1.0 (https://github.com/dllu/demosaic)"
        )
        for i, entry in enumerate(plan["approved"] + plan["new"]):
            marker = outcomes / (entry["id"] + ".json")
            if marker.exists():
                continue
            while shutil.disk_usage(OUT).free < 98 * 2**30:
                time.sleep(30)
            try:
                source = download(session, entry)
                result = make(entry, source, bank)
            except (
                requests.RequestException,
                ValueError,
                rawpy.LibRawError,
                FileNotFoundError,
            ) as exc:
                result = {"status": "source-or-decode-error", "reason": str(exc)}
            put(marker, {"source": entry, **result})
            if i % 10 == 0:
                print(i, result["status"], flush=True)
            if not entry["previously_approved"]:
                time.sleep(2)


if __name__ == "__main__":
    with lock(ROOT / "native.lock"):
        run()
