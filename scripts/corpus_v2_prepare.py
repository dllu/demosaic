"""Verify, screen and linearly bin the queued Commons originals. CPU only."""

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from corpus_v2_holdouts import Holdouts, dates, display_thumbnail, hashes, signature
from corpus_v2_queue import GIB, ROOT, SOURCE, database, lock, sha
from PIL import Image, ImageCms, ImageOps
from scipy.ndimage import sobel

Image.MAX_IMAGE_PIXELS = 120_000_000
SRGB = ImageCms.createProfile("sRGB")
LEVELS = np.arange(256, dtype=np.float64) / 255
LUT = np.where(LEVELS <= 0.04045, LEVELS / 12.92, ((LEVELS + 0.055) / 1.055) ** 2.4).astype(
    "float32"
)
AI = re.compile(
    r"topaz|gigapixel|photo ai|waifu2x|real.esrgan|upscayl|super resolution|luminar ai",
    re.IGNORECASE,
)
VERSION = "qi-linear-v2.3"
REVIEW_LOCK = threading.Lock()


def scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").rstrip("\0")
    if isinstance(value, (tuple, list)):
        return [scalar(v) for v in value]
    if value is None or isinstance(value, (str, int)):
        return value
    try:
        number = float(value)
    except (ValueError, TypeError, ZeroDivisionError):
        return str(value)
    # Some cameras write 0/0 for every GPS component when location is disabled.
    return number if math.isfinite(number) else None


def metadata(image):
    main = image.getexif()
    sub = main.get_ifd(0x8769)
    gps = main.get_ifd(0x8825)
    info = {
        name: scalar(sub.get(tag, main.get(tag)))
        for name, tag in {
            "make": 271,
            "model": 272,
            "software": 305,
            "lens": 42036,
            "iso": 34855,
            "shutter": 33434,
            "aperture": 33437,
            "focal_mm": 37386,
            "colorspace": 40961,
            "date_original": 36867,
        }.items()
    }
    info.update(
        day=dates(image),
        gps={str(k): scalar(v) for k, v in gps.items() if k in (1, 2, 3, 4)},
        icc_sha256=hashlib.sha256(image.info["icc_profile"]).hexdigest()
        if image.info.get("icc_profile")
        else None,
        jpeg_quant_mean=float(np.mean(list(image.quantization.values())))
        if getattr(image, "quantization", None)
        else None,
    )
    return info


def bands(image, factor):
    w, h = image.size
    result = np.empty((h // factor, w // factor, 3), np.uint16)
    for top in range(0, h // factor, 24):
        count = min(24, h // factor - top)
        pixels = np.asarray(
            image.crop((0, top * factor, result.shape[1] * factor, (top + count) * factor))
        )
        linear = LUT[pixels].reshape(count, factor, result.shape[1], factor, 3)
        result[top : top + count] = np.rint(linear.mean(axis=(1, 3)) * 65535).astype(np.uint16)
    return result


def tiff16(path, image, factor, root, key):
    """ImageMagick Q16 + LittleCMS preserves RGB16 samples through profile conversion."""
    w, h = image.size
    w, h = w // factor, h // factor
    dest = root / "staging" / (key + ".rgb16.tmp")
    cmd = [
        "convert",
        "-limit",
        "thread",
        "1",
        "-limit",
        "memory",
        "512MiB",
        "-limit",
        "map",
        "1GiB",
        str(path) + "[0]",
        "-auto-orient",
        "-alpha",
        "off",
        "-profile",
        "/usr/share/color/icc/sRGB.icc",
        "-colorspace",
        "RGB",
        "-crop",
        f"{w * factor}x{h * factor}+0+0",
        "+repage",
        "-scale",
        f"{w}x{h}!",
        "-depth",
        "16",
        "-endian",
        "LSB",
        "rgb:" + str(dest),
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
            env={**os.environ, "MAGICK_TEMPORARY_PATH": str(root / "staging")},
        )
        return np.fromfile(dest, dtype="<u2").reshape(h, w, 3)
    finally:
        dest.unlink(missing_ok=True)


def edge_statistics(patches):
    # Isolated, straight, near-achromatic step profiles. Measure subpixel midpoint
    # displacement and excursions beyond the two local plateaus in the same units.
    offsets = []
    overshoots = []
    fringes = []
    for rgb in patches:
        for lines in (rgb, rgb.transpose(1, 0, 2)):
            profiles = np.lib.stride_tricks.sliding_window_view(lines[::8], 13, axis=1)
            profiles = profiles.transpose(0, 1, 3, 2).reshape(-1, 13, 3)
            lo = profiles[:, :3].mean(axis=1)
            hi = profiles[:, -3:].mean(axis=1)
            contrast = (hi - lo).mean(axis=1)
            # Center the gradient so adjacent samples of the same edge don't dominate.
            g = np.diff(profiles.mean(axis=-1), axis=1)
            valid = (abs(contrast) > 0.35) & (np.ptp(lo, axis=1) < 0.1) & (np.ptp(hi, axis=1) < 0.1)
            valid &= abs(g[:, 5:7]).max(axis=1) >= abs(g).max(axis=1)
            valid &= (profiles[:, :3].std(axis=1).max(axis=1) < 0.04) & (
                profiles[:, -3:].std(axis=1).max(axis=1) < 0.04
            )
            if not valid.any():
                continue
            norm = (profiles[valid] - lo[valid, None]) / (hi[valid, None] - lo[valid, None])
            cross = (norm[:, :-1] <= 0.5) & (norm[:, 1:] > 0.5)
            keep = (cross.sum(axis=1) == 1).all(axis=1)
            if not keep.any():
                continue
            norm = norm[keep]
            index = cross[keep].argmax(axis=1)[:, None, :]
            a = np.take_along_axis(norm, index, axis=1)[:, 0]
            b = np.take_along_axis(norm, index + 1, axis=1)[:, 0]
            mid = index[:, 0] + (0.5 - a) / (b - a)
            offsets.extend(np.abs(mid[:, [0, 2]] - mid[:, 1:2]).max(axis=1))
            overshoots.extend(
                np.maximum(norm.max(axis=(1, 2)) - 1, -norm.min(axis=(1, 2))).clip(0, None)
            )
            core = profiles[valid][keep, 3:-3]
            fringes.extend(np.max(abs((core[..., 0] + core[..., 2]) / 2 - core[..., 1]), axis=1))
    return {
        "edge_count": len(offsets),
        "ca_px": float(np.median(offsets)) if offsets else None,
        "overshoot_p90": float(np.quantile(overshoots, 0.9)) if offsets else None,
        "fringe_p90": float(np.quantile(fringes, 0.9)) if offsets else None,
    }


def wavelet_noise(a):
    d = (a[::2, ::2] - a[1::2, ::2] - a[::2, 1::2] + a[1::2, 1::2]) * 0.5
    return float(np.median(abs(d - np.median(d))) / 0.67449)


def noise_channels(rgb):
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return wavelet_noise(y), max(wavelet_noise(rgb[..., 0] - y), wavelet_noise(rgb[..., 2] - y))


def metrics(image, binned, thumb):
    patches = []
    for y in np.linspace(0, image.height - 64, 6, dtype=int):
        for x in np.linspace(0, image.width - 64, 6, dtype=int):
            patches.append(np.asarray(image.crop((x, y, x + 64, y + 64)), dtype=np.float32) / 255)
    regions = []
    for rgb in patches:
        luma = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        if np.mean((luma < 0.01) | (luma > 0.99)) > 0.1:
            continue
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        regions.append(
            (
                np.abs(np.diff(luma, axis=0)).mean() + np.abs(np.diff(luma, axis=1)).mean(),
                *noise_channels(rgb),
                *noise_channels(linear),
            )
        )
    flat = sorted(regions)[: max(1, math.ceil(len(regions) * 0.1))]
    sharp = []
    bin_noise = []
    for y in np.linspace(0, binned.shape[0] - 64, 6, dtype=int):
        for x in np.linspace(0, binned.shape[1] - 64, 6, dtype=int):
            tile = binned[y : y + 64, x : x + 64, 1].astype(np.float32) / 65535
            rgb = binned[y : y + 64, x : x + 64].astype(np.float32) / 65535
            display = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
            if np.mean((tile < 0.001) | (tile > 0.98)) < 0.1:
                bin_noise.append(
                    (
                        np.abs(np.diff(tile, axis=0)).mean() + np.abs(np.diff(tile, axis=1)).mean(),
                        *noise_channels(display),
                    )
                )
            sharp.append(float(np.mean(sobel(tile, 0) ** 2 + sobel(tile, 1) ** 2)))
    bin_flat = sorted(bin_noise)[: max(1, math.ceil(len(bin_noise) * 0.1))]
    pix = binned[::4, ::4]
    return dict(
        noise_y=float(np.median([r[1] for r in flat])) if flat else None,
        noise_c=float(np.median([r[2] for r in flat])) if flat else None,
        linear_noise_y=float(np.median([r[3] for r in flat])) if flat else None,
        linear_noise_c=float(np.median([r[4] for r in flat])) if flat else None,
        binned_noise_y=float(np.median([r[1] for r in bin_flat])) if bin_flat else None,
        binned_noise_c=float(np.median([r[2] for r in bin_flat])) if bin_flat else None,
        sharpness_p90=float(np.quantile(sharp, 0.9)),
        white=float((pix.min(axis=2) > 65000).mean()),
        black=float((pix.max(axis=2) < 20).mean()),
        chroma_p95=float(np.quantile(np.ptp(thumb.astype(float), axis=2), 0.95) / 255),
        **edge_statistics(patches),
    )


def classify(m, exif, bytes_per_pixel, is_jpeg):
    hard = []
    soft = []
    iso = exif["iso"]
    if isinstance(iso, list):
        iso = iso[0] if iso else None
    if isinstance(iso, (int, float)) and iso > 800:
        # Leaf litter and branches can fill even the flattest binned tile.
        # Require independent evidence in the original before hard rejection.
        source_noise = max(m["noise_y"] or 0, m["noise_c"] or 0)
        binned_noise = max(m["binned_noise_y"] or 0, m["binned_noise_c"] or 0)
        if source_noise > 0.012 and binned_noise > 0.006:
            hard.append("high ISO with residual binned noise")
        else:
            soft.append("high ISO")
    if AI.search(str(exif["software"])):
        hard.append("enhancement software")
    if is_jpeg and bytes_per_pixel < 0.20:
        soft.append("low JPEG byte density")
    if m["chroma_p95"] < 0.008:
        hard.append("near monochrome")
    if m["white"] > 0.15 or m["black"] > 0.30:
        soft.append("large clipped area")
    if m["sharpness_p90"] < 0.001:
        soft.append("low peak detail")
    if max(m["noise_y"] or 0, m["noise_c"] or 0) > 0.012:
        soft.append("flat-patch noise")
    if m["edge_count"] >= 6:
        if m["ca_px"] > 0.8 or m["fringe_p90"] > 0.18:
            soft.append("color fringe")
        if m["overshoot_p90"] > 0.15:
            soft.append("edge overshoot")
    return hard, soft


def review_files(review):
    return sorted(review.glob("*.png"))


def process(row, bank, root):
    key = row["id"]
    raw = json.loads(row["metadata"])
    path = Path(row["original"])
    staged = path.is_relative_to(root / "staging")
    if not staged and not path.is_relative_to(SOURCE / "images"):
        raise ValueError("Unexpected original location")
    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(2**20):
            sha1.update(chunk)
            sha256.update(chunk)
    if sha1.hexdigest() != key or path.stat().st_size != row["bytes"]:
        return "integrity_error", {"reason": "Original SHA1 or length differs"}
    out = {"version": VERSION, "source_sha256": sha256.hexdigest()}
    with Image.open(path) as original:
        if original.width * original.height > 120_000_000 or sorted(original.size) != sorted(
            (raw["width"], raw["height"])
        ):
            return "excluded", {**out, "reason": "dimensions contradict catalogue"}
        exif = metadata(original)
        out["exif"] = exif
        if (
            protected_day(exif)
            or (row["author"], exif["day"]) in bank.days
            or (row["author"], signature(raw["title"])) in bank.titles
        ):
            return "overlap", {
                **out,
                "reason": "protected camera/date or held-out author/date/title series",
            }
        bits = max(getattr(original, "tag_v2", {}).get(258, (8,)))
        color = original.mode
        icc = original.info.get("icc_profile")
        if color not in ("RGB", "L") or (not icc and exif["colorspace"] not in (None, 1)):
            return "excluded", {
                **out,
                "reason": "unresolved color space or unsupported channels",
                "mode": color,
            }
        image = ImageOps.exif_transpose(original)
        if icc:
            image = ImageCms.profileToProfile(
                image, ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB, outputMode="RGB"
            )
        else:
            image = image.convert("RGB")
        previous = raw.get("previous_cache")
        reuse = previous and row["factor"] == 4 and bits <= 8
        if reuse:
            cache = Path(previous)
            if sha(cache) != raw["previous_cache_sha256"]:
                raise RuntimeError("Bound legacy cache changed")
            binned = np.load(cache, allow_pickle=False, mmap_mode="r")
        elif bits > 8:
            if original.format != "TIFF" or bits != 16:
                return "excluded", {**out, "reason": "unsupported original sample precision"}
            binned = tiff16(path, image, row["factor"], root, key)
        else:
            binned = bands(image, row["factor"])
        if binned.dtype != np.uint16 or binned.shape != (
            image.height // row["factor"],
            image.width // row["factor"],
            3,
        ):
            raise ValueError("Binned metadata differs")
        thumb = display_thumbnail(binned)
        nearest, distance = bank.match(thumb)
        out.update(
            nearest_heldout=nearest,
            hamming=distance,
            hashes=hashes(thumb),
            bits=bits,
            bytes_per_pixel=row["bytes"] / (image.width * image.height),
            shape=list(binned.shape),
        )
        if distance <= 6:
            return "overlap", {**out, "reason": "perceptual held-out match"}
        m = metrics(image, binned, thumb)
        out["metrics"] = m
        hard, soft = classify(m, exif, out["bytes_per_pixel"], original.format == "JPEG")
        out.update(hard=hard, soft=soft, quality_weight=max(0.25, 1 - 0.2 * len(soft)))
        kind = "reject" if hard else "borderline" if soft else "accept"
        # Deterministic audit candidates include rejected originals before staging is released.
        review = root / "review" / kind
        review.mkdir(parents=True, exist_ok=True)
        # At most 200 examples per stratum; retain a native, unchanged center patch plus scene context.
        # A hash-priority reservoir is independent of download order. A ranked cutoff
        # limits filesystem traffic once the reservoir fills.
        with REVIEW_LOCK:
            sample = review_files(review)
            if len(sample) < 200 or key < sample[-1].stem:
                w, h = image.size
                x = (w - 160) // 2
                y = (h - 160) // 2
                panel = Image.new("RGB", (320, 160))
                small = image.resize(
                    (max(1, round(w * 160 / max(w, h))), max(1, round(h * 160 / max(w, h)))),
                    Image.Resampling.BOX,
                )
                panel.paste(small, (0, 0))
                panel.paste(image.crop((x, y, x + 160, y + 160)), (160, 0))
                panel.save(review / (key + ".png"))
                if len(sample) >= 200:
                    sample[-1].unlink(missing_ok=True)
                out["review_roi"] = [x, y, 160, 160]
        if hard:
            return "rejected", out
        if not reuse:
            cache = root / "binned" / key[:2] / (key + ".npy")
            cache.parent.mkdir(exist_ok=True, parents=True)
            tmp = cache.with_suffix(".npy.tmp")
            with tmp.open("wb") as f:
                np.save(f, binned, allow_pickle=False)
            tmp.replace(cache)
        out.update(
            cache=str(cache), cache_sha256=raw["previous_cache_sha256"] if reuse else sha(cache)
        )
        return "prepared", out


def protected_day(exif):
    # Missing camera metadata is common on exported JPEGs. Protect entire shooting dates.
    return exif["day"] in {
        "2023-12-31",
        "2026-02-06",
        "2026-11-21",
        "2019-05-19",
        "2019-10-13",
        "2021-06-11",
    }


def prepare(root, workers, reserve, limit):
    db = database(root)
    bank = Holdouts(root / "holdouts.json")
    recipe = json.dumps(
        {"code": sha(__file__), "holdouts": sha(root / "holdouts.json"), "version": VERSION},
        sort_keys=True,
    )
    old = db.execute("select value from settings where key='prepare'").fetchone()
    if old and old[0] != recipe:
        raise RuntimeError("Changed preparation recipe")
    db.execute("insert or ignore into settings values ('prepare',?)", (recipe,))
    db.commit()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        while not limit or done < limit:
            if shutil.disk_usage(root).free < reserve + 2 * GIB:
                print("Waiting for external free space", flush=True)
                time.sleep(30)
                continue
            take = min(workers, limit - done) if limit else workers
            batch = []
            states = ("local", "ready") if done % (workers * 6) == 0 else ("ready", "local")
            for state in states:
                batch += db.execute(
                    "select * from jobs where state=? order by position,id limit ?",
                    (state, take - len(batch)),
                ).fetchall()
            if not batch:
                if not db.execute("select 1 from jobs where state='pending' limit 1").fetchone():
                    break
                time.sleep(3)
                continue
            futures = [pool.submit(process, r, bank, root) for r in batch]
            for row, future in zip(batch, futures, strict=True):
                try:
                    state, out = future.result()
                except (
                    ImageCms.PyCMSError,
                    Image.DecompressionBombError,
                    SyntaxError,
                    ValueError,
                    subprocess.SubprocessError,
                ) as exc:
                    state, out = "decode_error", {"reason": str(exc)}
                except OSError as exc:
                    if exc.errno is not None:
                        raise
                    state, out = "decode_error", {"reason": str(exc)}
                db.execute(
                    "update jobs set state=?,outcome=? where id=?",
                    (state, json.dumps(out, allow_nan=False), row["id"]),
                )
                db.commit()
                if row["state"] == "ready":
                    Path(row["original"]).unlink(missing_ok=True)
                done += 1
                if done % 100 == 0 or state.endswith("error"):
                    print(done, state, row["id"], out.get("reason", ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    ap.add_argument("--reserve-gib", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    with lock(ROOT / "prepare.lock"):
        prepare(ROOT, a.workers, a.reserve_gib * GIB, a.limit)
