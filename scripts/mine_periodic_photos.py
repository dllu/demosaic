"""Rank native training crops by recurring signed-frequency power in disjoint image windows."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fixed_qualitative import sha
from scipy.fft import rfft2
from scipy.ndimage import uniform_filter


def scores(photo):
    # The 300 px training canvases are linear RGB. Four neighboring, disjoint
    # 112 px windows distinguish recurring texture from a single isolated edge.
    width = 112
    height, length = photo.shape[:2]
    y, x = (height - 2 * width) // 2, (length - 2 * width) // 2
    block = photo[y : y + 2 * width, x : x + 2 * width].astype(np.float32)
    gray = np.sqrt((block @ np.array([0.22, 0.70, 0.08], np.float32)) / 65535)
    windows = gray.reshape(2, width, 2, width).transpose(0, 2, 1, 3).reshape(4, width, width)
    centered = windows - uniform_filter(windows, (1, 15, 15), mode="reflect")
    hann = np.hanning(width).astype(np.float32)
    power = np.abs(rfft2(centered * hann[:, None] * hann)) ** 2
    power = np.fft.fftshift(power, axes=1)
    local = uniform_filter(power, (1, 3, 3), mode="nearest")
    background = uniform_filter(power, (1, 11, 11), mode="nearest")
    ky, kx = np.meshgrid(
        np.arange(-width // 2, width // 2), np.arange(1 + width // 2), indexing="ij"
    )
    freq = np.hypot(kx, ky) / width
    mask = (freq > 0.026) & (freq < 0.23)
    # Normalize each window to its own AC content. This allows a faint weave
    # in one area to support a bright weave in another. A constant patch cannot
    # supply evidence through numerical FFT noise.
    noise = power[:, mask].mean(1)[:, None, None] + 1.0e-4
    evidence = np.maximum(local / (background + 0.15 * noise) - 1.0, 0)
    evidence *= local / (local + noise)
    # An isolated edge produces a ridge along its normal. Require a peak
    # relative to both neighbors on that same ray, in three separate windows.
    radius = np.maximum(np.hypot(kx, ky), 1)
    neighbors = []
    for delta in (-3.5, 3.5):
        coef = 1 + delta / radius
        sx = np.rint(kx * coef).astype(int).clip(0, width // 2)
        sy = (np.rint(ky * coef).astype(int) + width // 2).clip(0, width - 1)
        neighbors.append(local[:, sy, sx])
    contrast = local / (np.maximum(*neighbors) + 0.35 * noise)
    evidence *= np.maximum(contrast - 1, 0) / (contrast + 1)
    shared = np.sort(evidence, axis=0)[1] * mask
    pos = np.unravel_index(shared.argmax(), shared.shape)
    angle = np.arctan2(ky, kx)
    distinct = np.abs(np.sin(angle - angle[pos])) >= 0.45
    second = np.unravel_index((shared * distinct).argmax(), shared.shape)
    return {
        "strength": [round(float(shared[k]), 5) for k in (pos, second)],
        "frequency": [[int(kx[k]), int(ky[k])] for k in (pos, second)],
        "ac_rms": round(float(np.mean(centered**2) ** 0.5), 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    bank_file = args.bank / "bank.json"
    bank = json.loads(bank_file.read_text())
    if (
        sha(manifest) != bank["manifest_sha256"]
        or bank["manifest_sha256"] != cfg["manifest_sha256"]
    ):
        raise ValueError("Training bank and source manifest differ")
    if bank["code_sha256"] != sha(Path("scripts/prepare_ca_scenes.py")):
        raise ValueError("Verify the source order of the frozen training bank")
    photos = [row for row in map(json.loads, manifest.open()) if row["split"] == "train"]
    if len(photos) != cfg["train_sources"] or len({row["id"] for row in photos}) != len(photos):
        raise ValueError("Unexpected training split")
    order = []
    for j, i in enumerate(np.random.default_rng(74380 + bank["bank"]).permutation(len(photos))):
        order.append(int(i))
        if j % 5 == 0:
            order.append(-1)
    args.output.mkdir(exist_ok=True, parents=True)
    recipe = {
        "bank": sha(bank_file),
        "source": sha(Path(__file__)),
        "manifest": sha(manifest),
        "window": 112,
    }
    record = args.output / "recipe.json"
    if record.exists() and json.loads(record.read_text()) != recipe:
        raise ValueError("Incompatible mining recipe")
    record.write_text(json.dumps(recipe, indent=2) + "\n")
    starts = np.cumsum([0] + [v["count"] for v in bank["shards"]])

    def shard(item):
        j, meta = item
        destination = args.output / (Path(meta["file"]).stem + ".json")
        if destination.exists():
            return
        path = args.bank / meta["file"]
        if sha(path) != meta["sha256"]:
            raise ValueError(f"Training shard changed: {path}")
        data = np.load(path, mmap_mode="r")
        rows = []
        for local, i in enumerate(order[starts[j] : starts[j + 1]]):
            if i >= 0:
                rows.append(dict(id=photos[i]["id"], offset=local, **scores(data[local])))
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps({"shard": meta, "rows": rows}, separators=(",", ":")) + "\n")
        tmp.replace(destination)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(shard, enumerate(bank["shards"])))


if __name__ == "__main__":
    main()
