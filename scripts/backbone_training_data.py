"""Matched, source-disjoint stage-one data stream for the native backbone bakeoff."""

import json
import math
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from benchmark_sensor_backbones import ROOT, digest
from naf_sensor_training import TrainingBank, native_labels
from pixelshift_training import PixelShiftBank
from unified_frame_training import calibrate_adc
from unified_training_data import PROFILES, native

from demosaic.cfa import PATTERNS, color_indices, mosaic

SEED = 68154329
DOMAINS = (
    np.random.default_rng(SEED)
    .permutation(
        ["photo"] * 75 + ["paired"] * 15 + ["native"] * 5 + ["pixelshift"] * 3 + ["flat"] * 2
    )
    .tolist()
)


@lru_cache(maxsize=3)
def source_order(epoch, total):
    return np.random.default_rng(SEED + 23 * epoch).permutation(total)


class VerifiedPhotos:
    """Share digest checks across optimizer resumes on this machine's local filesystem."""

    def __init__(self, database):
        database.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS verified (sha TEXT, device INTEGER, inode INTEGER, "
            "bytes INTEGER, modified INTEGER, changed INTEGER, "
            "PRIMARY KEY (sha, device, inode, bytes, modified, changed)) WITHOUT ROWID"
        )

    @staticmethod
    def identity(path):
        s = path.stat()
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

    def check(self, path, expected):
        identity = self.identity(path)
        key = (expected, *identity)
        row = self.connection.execute(
            "SELECT 1 FROM verified WHERE (sha,device,inode,bytes,modified,changed) = (?,?,?,?,?,?)",
            key,
        ).fetchone()
        if row is None:
            if digest(path) != expected or self.identity(path) != identity:
                raise ValueError(f"Photo changed: {path}")
            with self.connection:
                self.connection.execute("INSERT OR IGNORE INTO verified VALUES (?,?,?,?,?,?)", key)
        return row is None


class StageOne:
    def __init__(self):
        cfg = json.loads(Path("configs/ca-corpus.json").read_text())
        self.manifest = Path(cfg["manifest"])
        if digest(self.manifest) != cfg["manifest_sha256"]:
            raise ValueError("Changed training source manifest")
        with self.manifest.open() as src:
            self.rows = [r for r in map(json.loads, src) if r["split"] == "train"]
        if len(self.rows) != cfg["train_sources"] or len({r["id"] for r in self.rows}) != len(
            self.rows
        ):
            raise ValueError("Unexpected QI source membership")
        self.verified = VerifiedPhotos(ROOT / "verified-photos.sqlite3")
        root = Path(".cache/unified-v10/data")
        self.paired = TrainingBank(root / "paired")
        self.native = TrainingBank(root / "native")
        self.pixelshift = PixelShiftBank(root / "pixelshift/train")
        self.sources = {
            "photo": cfg["manifest_sha256"],
            "paired": self.paired.index_sha,
            "native": self.native.index_sha,
            "pixelshift": self.pixelshift.index_sha,
        }
        expected = {
            "paired": "4bdcf864b7f12dcd5794b92d5cf17cb019f1ed8bbe8a84d3ef7123ec654bdcfd",
            "native": "6a4e4dcee8a2d71516bd94258d0c637f2992980b3ea3f140cf8e609d8e3ddac7",
            "pixelshift": "6fddddc34c0895df592734c2de31d13cb8ce5043e264422c3b0e8651ede2d8d9",
        }
        if any(self.sources[k] != v for k, v in expected.items()):
            raise ValueError("Measured camera or PixelShift training bank changed")
        self.patterns = torch.stack([color_indices(k, device="cuda") for k in PATTERNS])

    def photos(self, first, count, size, rng):
        arrays = []
        for pos in range(first, first + count):
            epoch, offset = divmod(pos, len(self.rows))
            row = self.rows[source_order(epoch, len(self.rows))[offset]]
            path = self.manifest.parent / row["cache"]
            self.verified.check(path, row["cache_sha256"])
            img = np.load(path, mmap_mode="r")
            y, x = (int(rng.integers(max(1, d - size + 1))) for d in img.shape[:2])
            img = img[y : y + size, x : x + size]
            if min(img.shape[:2]) < size:
                img = np.pad(
                    img,
                    ((0, size - img.shape[0]), (0, size - img.shape[1]), (0, 0)),
                    mode="reflect",
                )
            img = np.rot90(img, int(rng.integers(4)))
            arrays.append(img[::-1] if rng.integers(2) else img)
        return torch.from_numpy(np.stack(arrays)).cuda().int()

    def batch(self, step, offset, n, size, effective):
        # Each architecture sees identical source IDs, crops, noise and optimizer batches.
        cycle, i = divmod(step - 1, len(DOMAINS))
        kind = DOMAINS[i]
        first = (cycle * DOMAINS.count(kind) + DOMAINS[:i].count(kind)) * effective + offset
        seed = SEED + step * 8192 + offset
        rng = np.random.default_rng(seed)
        g = torch.Generator(device="cuda").manual_seed(seed)
        if kind == "paired":
            p = self.paired.batch(first, n, rng)
            b = native_labels(
                p["packed"],
                p["colors"],
                p["sensor_reference"],
                p["wb"],
                p["matrix"],
                p["shot"],
                p["read"],
                kind,
            )
            b.update(mask=p["sensor_mask"], coarse=p["coarse"])
        elif kind == "pixelshift":
            b = self.pixelshift.observation(n, min(size, 320), g, rng)
        else:
            if rng.random() < 0.1:
                shot, read = 0.0, 0.0
            elif rng.random() < 0.15:
                shot, read = PROFILES[int(rng.integers(1, len(PROFILES)))]
            else:
                shot = math.exp(rng.uniform(math.log(PROFILES[1][0]), math.log(PROFILES[-1][0])))
                read_e = math.exp(rng.uniform(math.log(0.5), math.log(16)))
                read = (shot * read_e) ** 2
            if kind == "native":
                p = self.native.batch(first, n, rng)
                target = (
                    p["camera_rgb"]
                    * torch.empty(n, 1, 1, 1, device="cuda").uniform_(-2.8, 1.5, generator=g).exp2()
                )
                colors = self.patterns[torch.randint(4, (n,), device="cuda", generator=g)]
                signal = mosaic(target, colors).clamp_min(0)
                obs = torch.poisson(signal / shot, generator=g) * shot if shot else signal
                raw = obs + torch.randn(obs.shape, device="cuda", generator=g) * math.sqrt(read)
                wb, matrix = p["wb"], p["matrix"]
            else:
                scene = (
                    self.photos(first, n, size, rng)
                    if kind == "photo"
                    else torch.zeros(n, size, size, 3, device="cuda")
                )
                raw, colors, wb, target, matrix = native(
                    scene,
                    size,
                    g,
                    shot,
                    read,
                    flat=kind == "flat",
                    return_matrix=True,
                    natural_exposure=True,
                    sensor_radiance=True,
                    exposure_range=(-3.2, 2.0),
                    natural_fraction=0.5,
                    quantize=False,
                )
            b = native_labels(
                raw,
                colors,
                target,
                wb,
                matrix,
                raw.new_full((n,), shot),
                raw.new_full((n,), read),
                kind,
            )
            b["raw"] = b["raw"].clamp_min(-0.025)
        calibrate_adc(b, g)
        return b
