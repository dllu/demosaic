"""Lookup for released restoration weights, cached downloads and the bundled CA model."""

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from .safety import inference_path

UNIFIED_GAT_SHA256 = "e5919cb653d15a893094201e0de126487fd7f6028a2a9fb12f5eca64d75c6c53"
SPECTRAL_CA_SHA256 = "bb8498ee6278e68a84a0e87d9c9ac5f1b65b07aa10dcf94c4b87f10b9d582a8b"
DIRECT_CA_SHA256 = "288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7"

RELEASE = "https://github.com/dllu/demosaic/releases/download/models-1"


@dataclass(frozen=True)
class Mode:
    sha256: str
    tile: int
    overlap: int
    batch_size: int


MODES = {
    "fast": Mode(
        "8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d",
        tile=1472,
        overlap=16,
        batch_size=1,
    ),
    "quality": Mode(
        "9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09",
        tile=512,
        overlap=64,
        batch_size=4,
    ),
}


def cache_directory():
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "demosaic"


def mode_digest(mode):
    if mode == "unified":
        return UNIFIED_GAT_SHA256
    if mode == "spectral-ca":
        return SPECTRAL_CA_SHA256
    if mode == "direct-ca":
        return DIRECT_CA_SHA256
    return MODES[mode].sha256


def checkpoint_path(mode):
    if mode == "unified":
        return Path(__file__).with_name("weights") / "unified-gat-frame.safetensors"
    if mode == "spectral-ca":
        return Path(__file__).with_name("weights") / "spectral-ca-measured.safetensors"
    if mode == "direct-ca":
        return Path(__file__).with_name("weights") / "ca-direct-v1.safetensors"
    directory = Path(os.environ.get("DEMOSAIC_MODEL_DIR") or cache_directory() / "models")
    path = directory.expanduser() / f"{mode}.safetensors"
    if path.is_file():
        return path
    path = inference_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {mode} weights to {path}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with urlopen(f"{RELEASE}/{path.name}", timeout=120) as source, temporary.open("wb") as out:
            shutil.copyfileobj(source, out)
        with temporary.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MODES[mode].sha256:
                raise ValueError(f"Downloaded {mode} checkpoint failed SHA256 verification")
        temporary.replace(path)
    return path
