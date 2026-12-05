"""Admit scene-disjoint, native four-shot Sony targets from the publisher's PixelShift200 archive."""

import argparse
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from demosaic.io import camera_matrix
from fixed_qualitative import sha

REVISION = "ae9ab96dc7958cfe7ac4afa03e7dfb045c831b4a"
ARCHIVE = "95d9f089bf437ea8e3c5e822fcdd8ea621fd879504f07af85003e101834c8216"
CALIBRATIONS = {
    100: "f92d20d5698b31c5878ddd3e4327b44527406fb732335bbc765cf1551866a533",
    101: "d142dec0e3cc246ccf08fed29775ca1d666c1c5f0a9204610f18788fa8b83ab6",
}
RELEASE = "https://huggingface.co/datasets/guochengqian/PixelShift200"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def calibration(directory):
    import rawpy

    result = []
    for scene, expected in CALIBRATIONS.items():
        path = directory / f"pixelshift_{scene}_1.ARW"
        if sha(path) != expected:
            raise ValueError(f"Calibration source changed: {path}")
        with rawpy.imread(str(path)) as raw:
            wb = np.array(raw.daylight_whitebalance[:3])
            result.append((wb / wb[1], raw.rgb_xyz_matrix[:3].copy()))
    for a, b in zip(*result, strict=True):
        np.testing.assert_allclose(a, b)
    return result[0]


def split_members(names):
    splits = {}
    for split, prefix in (("train", "train/train_rggb"), ("test", "test/test_rggb_1024")):
        pattern = re.compile(rf"{prefix}/pixelshift_(\d+)_crop_(\d+)\.mat")
        members = defaultdict(list)
        for name in sorted(names):
            if match := pattern.fullmatch(name):
                members[int(match[1])].append(name)
        splits[split] = members
    if splits["train"].keys() & splits["test"].keys():
        raise ValueError("Publisher train and test share a source scene")
    return splits


def green_disagreement(sites):
    """Fraction of 8x8 blocks with a repeatable signed difference between green exposures."""
    g, h = (sites[:, :, i].astype(np.float32) for i in (1, 2))
    diff = g - h

    # At low levels absorb one 14-bit code and read noise. At high levels allow a
    # small gain mismatch. Use the observed within-block uncertainty of the mean.
    def blocks(a):
        return a.reshape(a.shape[0] // 8, 8, a.shape[1] // 8, 8)

    bd = blocks(diff)
    mu = bd.mean(axis=(1, 3))
    se = bd.std(axis=(1, 3)) / 8
    signal = blocks((g + h) / 2).mean(axis=(1, 3))
    return float(np.mean(abs(mu) > 3.5 * se + 2 + 0.015 * signal))


def read_sites(archive, member, split, wb, xyz):
    content = io.BytesIO(archive.read(member))
    if split == "train":
        return loadmat(content, variable_names=["mat_crop"])["mat_crop"]
    import h5py

    with h5py.File(content) as f:
        md = f["metadata"]
        recorded = [md["red_gain"][0, 0], 1, md["blue_gain"][0, 0]]
        np.testing.assert_allclose(recorded, wb, rtol=1e-4)
        np.testing.assert_allclose(md["colormatrix"][:].T, xyz, rtol=1e-4)
        return f["raw"][:].T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--per-train-scene", type=int, default=32)
    p.add_argument("--per-test-crop", type=int, default=4)
    a = p.parse_args()
    if a.size <= 0 or a.size % 8:
        p.error("Use a positive patch size divisible by eight")
    archive_path = a.source / "scenes.zip"
    if sha(archive_path) != ARCHIVE:
        raise ValueError("Publisher archive digest differs")
    wb, xyz = calibration(a.source)
    binding = dict(
        source=RELEASE,
        revision=REVISION,
        archive_sha256=ARCHIVE,
        license=LICENSE,
        authors="Guocheng Qian, Yuanhao Wang, Jinjin Gu, Chao Dong, Wolfgang Heidrich, Bernard Ghanem, Jimmy S. Ren",
        derived="Native camera-space crops of registered four-exposure RGGB images, with source coordinates and coarse green disagreement",
        calibration_sources=CALIBRATIONS,
        maximum_code=16383,
        size=a.size,
        wb=wb.tolist(),
        xyz_to_camera=xyz.tolist(),
        matrix=camera_matrix(xyz).tolist(),
        recipe_sha256=sha(Path(__file__)),
        seed=659200,
    )
    with zipfile.ZipFile(archive_path) as archive:
        split = split_members(archive.namelist())
        if [len(d) for d in split.values()] != [104, 5]:
            raise ValueError("Unexpected source split")
        for tag, members in split.items():
            out = a.output / tag
            out.mkdir(exist_ok=True, parents=True)
            rows, sources = [], []
            for scene, names in sorted(members.items()):
                rng = np.random.default_rng(659200 + scene)
                accepted, details = [], []
                for idx, name in enumerate(names):
                    sites = read_sites(archive, name, tag, wb, xyz)
                    if sites.ndim != 3 or sites.shape[-1] != 4 or sites.dtype != np.int16:
                        raise ValueError(f"Unexpected source encoding: {name}")
                    if sites.min() < 0 or sites.max() > 16383:
                        raise ValueError(f"Source code outside the documented interval: {name}")
                    count = (
                        (a.per_train_scene + len(names) - 1 - idx) // len(names)
                        if tag == "train"
                        else a.per_test_crop
                    )
                    for _ in range(count):
                        for attempt in range(40):
                            y, x = [int(rng.integers(v - a.size + 1)) for v in sites.shape[:2]]
                            patch = sites[y : y + a.size, x : x + a.size]
                            discord = green_disagreement(patch)
                            # The fixed test samples retain all motion, with its score recorded.
                            if tag == "test" or discord <= 0.02:
                                details.append(
                                    dict(source=name, x=x, y=y, green_disagreement=discord)
                                )
                                accepted.append(patch.copy())
                                break
                if not accepted:
                    raise ValueError(f"No valid crops of source scene {scene}")
                path = out / f"scene-{scene:03d}.npz"
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(f, sites=np.stack(accepted))
                path.with_suffix(".partial").replace(path)
                rows.append(
                    dict(file=path.name, count=len(accepted), sha256=sha(path), scene=scene)
                )
                sources.append(dict(scene=scene, members=names, patches=details))
            (out / "index.json").write_text(
                json.dumps(dict(**binding, split=tag, shards=rows, sources=sources), indent=2)
                + "\n"
            )
            print(tag, len(rows), sum(row["count"] for row in rows), flush=True)


if __name__ == "__main__":
    main()
