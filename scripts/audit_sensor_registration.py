"""Check a blind two-scale radial registration against embedded tables and imposed Sony displacements."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from evaluate_real_radial import compare
from fixed_qualitative import CACHE, REGISTRY, checked, sha
from radial_registration import fit_frame

from demosaic.cfa import PATTERNS, color_indices, pack
from demosaic.frame_geometry import coordinates, radial_field, sensor_frame
from demosaic.io import read_raw
from demosaic.sensor_optics import DetectorGrid
from demosaic.unified_inference import camera_prior


def real_cases():
    registry = json.loads(REGISTRY.read_text())
    baseline = Path("docs/results/unified-frame-v7/real-radial.json")
    reference = json.loads(baseline.read_text())
    cases = {}
    for scene, b in reference["scenes"].items():
        src = registry["sources"][registry["scenes"][scene]["input"]]
        path = checked(CACHE / "sources" / Path(src["path"]).name, src["sha256"])
        if b["raw_sha256"] != src["sha256"]:
            raise ValueError("Unmatched reference capture")
        raw, meta = read_raw(path)
        h, w = raw.shape
        side = 112

        def grid(length):
            return (np.rint((np.arange(7) + 0.5) * (length - side) / 14).astype(int) * 2).tolist()

        xy = [(x, y) for y in grid(h) for x in grid(w)]
        packed = pack(
            torch.from_numpy(np.stack([raw[y : y + side, x : x + side] for x, y in xy]))[:, None]
        )
        position = coordinates(sensor_frame(xy, (h, w), device="cpu"), side, side)
        colors = color_indices(meta.pattern)[None].expand(len(xy), -1)
        tic = time.perf_counter()
        coeff = fit_frame(packed, colors, position, b["noise"]["shot"], b["noise"]["read"])
        seconds = time.perf_counter() - tic
        # Read EXIF only after the fit has finished.
        profile, _ = camera_prior(path, (h, w), "embedded")
        cases[scene] = dict(
            input=src["sha256"],
            noise=b["noise"],
            seconds=seconds,
            **compare(profile, coeff[0].numpy(), (h, w)),
        )
    return cases


def synthetic_cases(path):
    index = json.loads((path / "index.json").read_text())
    if index["split"] != "test" or {r["scene"] for r in index["shards"]} != {5, 10, 13, 49, 98}:
        raise ValueError("Expected held-out Sony scenes")
    patches = []
    for r in index["shards"]:
        f = checked(path / r["file"], r["sha256"])
        with np.load(f) as v:
            patches.extend(v["sites"][:, 100:212, 100:212])
    sites = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float() / 16383
    photos = torch.stack((sites[:, 0], sites[:, 1:3].mean(1), sites[:, 3]), 1)
    n = 49
    xy = [
        (int(x), int(y))
        for y in np.linspace(0, 4000 - 112, 7)
        for x in np.linspace(0, 6000 - 112, 7)
    ]
    positions = coordinates(sensor_frame(xy, (4000, 6000), device="cpu"), 112, 112)
    colors = torch.stack([color_indices(c) for c in PATTERNS])[torch.arange(n) % 4]
    cases = []
    for name, coeff in (
        ("identity", [[0, 0, 0, 0], [0, 0, 0, 0]]),
        ("magnification", [[-3, 0, 0, 0], [2.5, 0, 0, 0]]),
        ("curved decentered", [[2.4, -3.7, 0.3, -0.14], [-1.4, 3.6, -0.12, 0.43]]),
    ):
        coeff = torch.tensor(coeff, dtype=torch.float32)[None]
        truth = radial_field(coeff, positions)
        grid = DetectorGrid(torch.empty(n, 4, 56, 56), colors, truth)
        for repeat in range(4):
            order = torch.randperm(
                len(photos), generator=torch.Generator().manual_seed(596544 + repeat)
            )[:n]
            true_color = photos[order]
            for kind, clean in (
                ("full color", true_color),
                ("neutral", true_color[:, 1:2].expand(-1, 3, -1, -1)),
            ):
                g = torch.Generator().manual_seed(799413 + repeat)
                mu = grid.project(clean)
                shot, read = ((1e-5, 2e-9), (0.0011, 2e-6))[repeat % 2]
                raw = (
                    (
                        torch.poisson(mu / shot, generator=g) * shot
                        + torch.randn(mu.shape, generator=g) * read**0.5
                    ).clamp(-0.03, 1)
                    * 16383
                ).round() / 16383
                fitted = fit_frame(raw, colors, positions, shot, read)
                err = (radial_field(fitted, positions) - truth).reshape(n, 2, 2, 112, 112)
                cases.append(
                    dict(
                        channels=kind,
                        lens=name,
                        repeat=repeat,
                        shot=shot,
                        read=read,
                        truth=coeff.tolist(),
                        fit=fitted.tolist(),
                        rms_px=err.square().sum(2).mean((0, 2, 3)).sqrt().tolist(),
                    )
                )
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pixelshift_test", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        report = dict(
            implementation=sha(Path(__file__).with_name("radial_registration.py")),
            evaluator=sha(Path(__file__)),
            registry=sha(REGISTRY),
            sony_index=sha(a.pixelshift_test / "index.json"),
            real=real_cases(),
            synthetic=synthetic_cases(a.pixelshift_test),
        )
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
