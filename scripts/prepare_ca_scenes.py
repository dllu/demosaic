"""Stage linear high-resolution training canvases before any lens or sensor operation."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from demosaic.data import smooth_scene, synthetic
from demosaic.textures import crossed_line_texture, weak_texture


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_receipt(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(json.dumps(value, indent=2) + "\n")
        temporary = f.name
    os.replace(temporary, path)


def synthetic_canvas(side, seed):
    rng = random.Random(seed)
    kind = rng.choice(("shapes", "relief", "texture", "mesh", "ramp"))
    if kind == "texture":
        rgb, _ = weak_texture(side, rng, pixel_scale=2)
    elif kind == "mesh":
        rgb, _ = crossed_line_texture(side, rng, pixel_scale=2)
    elif kind == "ramp":
        rgb = smooth_scene(side, rng, chroma_stops=4)
    else:
        rgb = synthetic(side, rng)
        if kind == "relief":
            # Light a smooth height field from a random direction. Retain the
            # cast of the material, gradient across a face and shading on its rim.
            height = gaussian_filter(rgb[0].numpy(), rng.uniform(1, 4))
            gy, gx = np.gradient(height)
            angle = rng.uniform(0, 2 * np.pi)
            shading = np.clip(
                0.7 + rng.uniform(1, 5) * (gx * np.cos(angle) + gy * np.sin(angle)), 0.1, 1.4
            )
            rgb = (0.3 * rgb + 0.7 * rgb.mean((1, 2), keepdim=True)) * torch.from_numpy(shading)
    return (rgb.permute(1, 2, 0).numpy().clip(0, 1) * 65535).round().astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--side", type=int, default=180, help="Linear source canvas side in pixels")
    args = parser.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    if digest(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Source manifest differs")
    with manifest.open() as f:
        photos = [row for row in map(json.loads, f) if row["split"] == "train"]
    if len({r["id"] for r in photos}) != len(photos) or len(photos) != cfg["train_sources"]:
        raise ValueError("Missing or duplicate training photos")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    side = args.side
    if side < 48:
        parser.error("Optical canvases need a guard border and at least 48 pixels per side")
    recipe = {
        "bank": args.bank,
        "side": side,
        "photo_sources": len(photos),
        "manifest_sha256": digest(manifest),
        "code_sha256": digest(__file__),
    }
    recipe_path = out / "recipe.json"
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError("Existing canvas bank has a different source or generator")
    write_receipt(recipe_path, recipe)
    endpoint = out / "bank.json"
    published = json.loads(endpoint.read_text()) if endpoint.exists() else None
    ids = [r["id"] for r in photos]
    indices = np.random.default_rng(74380 + args.bank).permutation(len(photos))
    # One procedural canvas for every five photographs, interleaved within shards.
    order = []
    for j, index in enumerate(indices):
        order.append(int(index))
        if j % 5 == 0:
            order.append(-1 - j // 5)

    def load(index):
        key = ids[index] if index >= 0 else f"procedural-{abs(index)}"
        seed = int.from_bytes(
            hashlib.sha256(f"scene/{args.bank}/{key}".encode()).digest()[:8], "little"
        )
        if index < 0:
            return synthetic_canvas(side, seed)
        rng = np.random.default_rng(seed)
        im = np.load(manifest.parent / photos[index]["cache"], mmap_mode="r")
        y, x = (int(rng.integers(n - side + 1)) for n in im.shape[:2])
        return np.array(im[y : y + side, x : x + side], copy=True)

    shards = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for start in range(0, len(order), 256):
            path = out / f"{start:06}.npy"
            chunk = order[start : start + 256]
            if not path.exists():
                with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
                    np.save(f, np.stack(list(workers.map(load, chunk))))
                    name = f.name
                os.replace(name, path)
            if np.load(path, mmap_mode="r").shape != (len(chunk), side, side, 3):
                raise ValueError(f"Invalid canvas shard {path}")
            shards.append({"file": path.name, "sha256": digest(path), "count": len(chunk)})
            if len(shards) % 50 == 0:
                print(start + len(chunk), flush=True)
    receipt = dict(recipe, procedural_sources=len(order) - len(photos), shards=shards)
    if published is not None and receipt != published:
        raise ValueError("Canvas bytes differ from the published bank")
    write_receipt(endpoint, receipt)


if __name__ == "__main__":
    main()
