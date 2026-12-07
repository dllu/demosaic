"""Start or resume isolated corpus-v2 workstation jobs with a shared resource budget."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from corpus_v2_queue import ROOT, lock, sha

REPO = Path(__file__).resolve().parents[1]
SLICE = "demosaiccorpus.slice"
WORKERS = {
    "fetch": ("queue", ["fetch"], 55),
    "prepare": ("prepare", [], 240),
    "categories": ("categories", [], 55),
    "content": ("content", [], 95),
    "media": ("screen_corpus_v2_media", [], 25),
    "native": ("native", [], 95),
    "owner": ("owner", [], 55),
}


def start(roles):
    frozen = ROOT / "recipes/production"
    frozen.mkdir(parents=True, exist_ok=True)
    sources = [
        *sorted((REPO / "scripts").glob("corpus_v2_*.py")),
        REPO / "scripts/screen_corpus_v2_media.py",
    ]
    for src in sources:
        dst = frozen / src.name
        if dst.exists() and sha(src) != sha(dst):
            raise RuntimeError(f"Existing production recipe differs from checkout: {src.name}")
        if not dst.exists():
            shutil.copy2(src, dst)
    # Copy read-only source descriptors, never secrets. The downloader obtains
    # only its descriptive User-Agent from the private Pupphoto config.
    dependencies = [
        REPO / "scripts" / (n + ".py")
        for n in (
            "audit_commons_dino_overlap",
            "build_commons_content_bank",
            "profile_raw_kernel_inference",
            "quarantine_commons_series",
            "prepare_public_raw_quarantine",
            "prepare_personal_raw_quarantine",
            "fetch_public_raw",
        )
    ]
    dependencies += [
        REPO / "src/demosaic" / (n + ".py") for n in ("prepare", "raw_clean", "color", "io")
    ]
    dependencies += [REPO.parent / "pupphoto/download_quality_images.py"]
    binding = {
        str(p): sha(p) for p in sorted([*(frozen / src.name for src in sources), *dependencies])
    }
    path = frozen / "source-binding.json"
    if path.exists() and json.loads(path.read_text()) != binding:
        raise ValueError("Dependency source binding changed")
    if not path.exists():
        path.write_text(json.dumps(binding, indent=2) + "\n")
    subprocess.run(
        [
            "systemctl",
            "--user",
            "set-property",
            "--runtime",
            SLICE,
            "CPUQuota=450%",
            "MemoryHigh=7G",
            "MemoryMax=8G",
            "IOWeight=10",
        ],
        check=True,
    )
    for label, (source, args, cpu) in WORKERS.items():
        if roles and label not in roles:
            continue
        unit = f"demosaic-corpus-v2-{label}"
        if (
            subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", unit], check=False
            ).returncode
            == 0
        ):
            continue
        script = f"{source}.py" if label == "media" else f"corpus_v2_{source}.py"
        command = [sys.executable, "-u", str(frozen / script), *args]
        if label in ("native", "owner"):
            # Decoding a 102 MP RAW requires several full-sensor floating-point
            # buffers. Serialize the native jobs while Commons continues.
            command = ["flock", str(ROOT / "native-memory.lock"), *command]
        subprocess.run(
            [
                "systemd-run",
                "--user",
                "--collect",
                f"--unit={unit}",
                f"--slice={SLICE}",
                "-p",
                "Restart=on-failure",
                "-p",
                "RestartSec=60s",
                "-p",
                "Nice=19",
                "-p",
                "IOSchedulingClass=idle",
                "-p",
                f"CPUQuota={cpu}%",
                "-p",
                f"WorkingDirectory={REPO}",
                "-p",
                f"StandardOutput=append:{ROOT}/{label}-production.log",
                "-p",
                "StandardError=inherit",
                "--setenv=CUDA_VISIBLE_DEVICES=",
                "--setenv=OMP_NUM_THREADS=1",
                "--setenv=OPENBLAS_NUM_THREADS=1",
                "--setenv=HF_HUB_OFFLINE=1",
                "--setenv=PYTHONDONTWRITEBYTECODE=1",
                "--setenv=PYTHONPATH=src:scripts",
                *command,
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=sorted(WORKERS))
    with lock(ROOT / "launch.lock"):
        start(parser.parse_args().only)
