"""Bind both frozen photo panels and screen against every old validation/test photo."""

import io
import json
import re
from pathlib import Path

import numpy as np
from corpus_v2_queue import ROOT, SOURCE, inventory, lock, sha
from PIL import Image, ImageCms, ImageOps
from scipy.fft import dctn


def display_thumbnail(pixels):
    # Orientations and image rendering must match for queries and held-out targets.
    # Average scene-linear channels first. Using an sRGB thumbnail of one side only
    # would shift both near-duplicate thresholds.
    channels = [
        np.asarray(
            Image.fromarray(pixels[..., i].astype("float32") / 65535).resize(
                (32, 32), Image.Resampling.BOX
            )
        )
        for i in range(3)
    ]
    linear = np.stack(channels, axis=-1).clip(0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.rint(srgb * 255).astype("uint8")


def hashes(thumb):
    grey = Image.fromarray(thumb).convert("L")
    small = np.asarray(grey.resize((9, 8), Image.Resampling.LANCZOS))
    spectrum = dctn(np.asarray(grey, dtype=float), norm="ortho")[:8, :8].ravel()
    # Exclude DC from the median and from the descriptor.
    spectrum[0] = 0
    return [
        int.from_bytes(np.packbits(mask).tobytes(), "big")
        for mask in [spectrum > np.median(spectrum[1:]), small[:, 1:] > small[:, :-1]]
    ]


def dates(image):
    exif = image.getexif()
    sub = exif.get_ifd(0x8769)
    # File modification time is not a capture timestamp.
    value = str(sub.get(36867) or sub.get(36868) or exif.get(36867) or "")
    day = value[:10].replace(":", "-")
    return day if re.fullmatch(r"\d{4}-\d\d-\d\d", day) else ""


def signature(title):
    words = re.sub(r"\d+", " ", title.casefold().removeprefix("file:").rsplit(".", 1)[0])
    return " ".join(re.findall(r"[^\W_]+", words))


def build(root):
    manifest, cfg = inventory()
    splits = json.loads(Path("docs/results/v11-backbone-gate0/source-splits.json").read_text())
    sources = splits["sources"]
    canonical = next(Path(s) for s in sources if s.endswith("/full/result.json"))
    repeat = next(Path(s) for s in sources if s.endswith("/confirm-snr-plan.json"))
    for p in (canonical, repeat):
        if sha(p) != sources[str(p)]:
            raise ValueError(f"Changed evaluation panel {p}")
    primary = {
        i
        for r in json.loads(canonical.read_text())["records"]
        if r["stage"] == "photo"
        for i in r["context"]["ids"]
        if not i.startswith("synthetic-")
    }
    six = {r["id"] for r in json.loads(repeat.read_text())["rows"]}
    if (
        len(primary) != 427
        or len(six) != 512
        or not all(manifest[i]["split"] == "val" for i in primary | six)
    ):
        raise ValueError("Held-out identities differ")
    panels = []
    for row in manifest.values():
        if row["split"] == "train":
            continue
        path = Path(cfg["manifest"]).parent / row["cache"]
        if sha(path) != row["cache_sha256"]:
            raise ValueError(f"Changed evaluation photo {path}")
        thumb = display_thumbnail(np.load(path, mmap_mode="r", allow_pickle=False))
        day = ""
        original = SOURCE / row["download_path"]
        if original.is_file():
            with Image.open(original) as image:
                day = dates(image)
        panels.append(
            {
                "id": row["id"],
                "title": row["title"],
                "author": row["author"],
                "date": day,
                "canonical": row["id"] in primary,
                "six_read": row["id"] in six,
                "hashes": hashes(thumb),
            }
        )
    fixed = Path("configs/fixed-qualitative.json")
    for label, row in json.loads(fixed.read_text())["sources"].items():
        path = Path(row["path"])
        if path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed qualitative source {path}")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original)
            icc = image.info.get("icc_profile")
            if icc:
                image = ImageCms.profileToProfile(
                    image,
                    ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                    ImageCms.createProfile("sRGB"),
                    outputMode="RGB",
                )
            rgb = np.asarray(image.convert("RGB").resize((512, 512), Image.Resampling.BOX)) / 255
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        panels.append(
            {
                "id": label,
                "title": path.name,
                "author": "",
                "date": "",
                "canonical": False,
                "six_read": False,
                "hashes": hashes(display_thumbnail(np.rint(linear * 65535).astype("uint16"))),
            }
        )
    tmp = root / "holdouts.json.tmp"
    tmp.write_text(
        json.dumps(
            {
                "manifest_sha256": cfg["manifest_sha256"],
                "canonical_sha256": sha(canonical),
                "repeat_sha256": sha(repeat),
                "fixed_sha256": sha(fixed),
                "photos": panels,
            }
        )
    )
    tmp.replace(root / "holdouts.json")
    print(len(panels), "reference images", flush=True)


class Holdouts:
    def __init__(self, path):
        rows = json.loads(path.read_text())["photos"]
        self.ids = [r["id"] for r in rows]
        self.bank = np.array([r["hashes"] for r in rows], dtype=np.uint64)
        self.days = set()
        self.titles = set()
        for r in rows:
            author = " ".join((r["author"] or "").casefold().split())
            if r["date"]:
                self.days.add((author, r["date"]))
            self.titles.add((author, signature(r["title"])))

    def match(self, thumb):
        minimum = 65
        nearest = None
        for turn in range(4):
            for view in (np.rot90(thumb, turn), np.rot90(thumb, turn)[:, ::-1]):
                distance = np.bitwise_count(
                    self.bank ^ np.array(hashes(view), dtype=np.uint64)
                ).min(axis=1)
                index = int(distance.argmin())
                if distance[index] < minimum:
                    minimum, nearest = int(distance[index]), self.ids[index]
        return nearest, minimum


if __name__ == "__main__":
    with lock(ROOT / "holdouts.lock"):
        build(ROOT)
