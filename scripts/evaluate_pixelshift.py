"""Score remosaicked held-out Sony four-shot targets with common CFA noise seeds."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from pixelshift_training import remosaic
from prepare_pixelshift_bank import ARCHIVE, REVISION

from demosaic.cfa import PATTERNS, color_indices
from demosaic.color import render
from demosaic.precision import ieee_fp32
from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode
from demosaic.unified_inference import load_unified


def score(pred, gt):
    mse = (pred[..., 12:-12, 12:-12] - gt[..., 12:-12, 12:-12]).square().mean((1, 2, 3))
    return (-10 * mse.clamp_min(1e-15).log10()).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    index = json.loads((a.data / "index.json").read_text())
    if (index["archive_sha256"], index["revision"], index["split"]) != (ARCHIVE, REVISION, "test"):
        raise ValueError("Expected the publisher's held-out Sony split")
    if {v["scene"] for v in index["shards"]} != {5, 10, 13, 49, 98}:
        raise ValueError("Unexpected evaluation scene")
    if a.checkpoint:
        digest = sha(a.checkpoint)
        model = load_unified(a.checkpoint, digest)[0]
    else:
        digest = mode_digest("quality")
        model = load_mode("quality", checkpoint_path("quality"), digest)[0]
    wb = torch.tensor(index["wb"], dtype=torch.float32, device="cuda")[None]
    matrix = torch.tensor(index["matrix"], dtype=torch.float32, device="cuda")[None]
    colors = torch.stack([color_indices(pattern, device="cuda") for pattern in PATTERNS])
    result = []
    with torch.inference_mode(), ieee_fp32():
        for shard in index["shards"]:
            path = a.data / shard["file"]
            if sha(path) != shard["sha256"]:
                raise ValueError("Four-shot evaluation shard changed")
            with np.load(path) as f:
                values = f["sites"]
            for i in range(0, len(values), 4):
                sites = (
                    torch.from_numpy(values[i : i + 4]).cuda().permute(0, 3, 1, 2).float() / 16383
                )
                signal, target = remosaic(sites, colors[: len(sites)])
                gain, mat = wb.expand(len(sites), -1), matrix.expand(len(sites), -1, -1)
                for k, (shot, read) in enumerate(
                    ((0.0, 0.0), (1e-5, 2e-9), (0.00016, 8e-8), (0.0011, 2e-6))
                ):
                    seed = 415973 + 2048 * shard["scene"] + 4 * i + k
                    gen = torch.Generator(device="cuda").manual_seed(seed)
                    obs = torch.poisson(signal / shot, generator=gen) * shot if shot else signal
                    obs = obs + torch.randn(obs.shape, device=obs.device, generator=gen) * read**0.5
                    obs = (obs.clamp(-0.03, 1) * 16383).round() / 16383
                    model.set_noise(shot, read)
                    pred = model(
                        obs, shot * obs.clamp_min(0) + read, colors[: len(sites)], gain, mat
                    )
                    lin = score(pred, target)
                    display = score(render(pred, gain, mat), render(target, gain, mat))
                    for j, (x, y) in enumerate(zip(lin, display, strict=True)):
                        result.append(
                            dict(
                                scene=shard["scene"],
                                patch=i + j,
                                pattern=tuple(PATTERNS)[j],
                                profile=k,
                                shot=shot,
                                read=read,
                                seed=seed,
                                linear_psnr=x,
                                srgb_psnr=y,
                            )
                        )
    means = {}
    for profile in range(4):
        scenes = defaultdict(list)
        for row in result:
            if row["profile"] == profile:
                scenes[row["scene"]].append([row["linear_psnr"], row["srgb_psnr"]])
        means[profile] = np.mean([np.mean(v, axis=0) for v in scenes.values()], axis=0).tolist()
    report = dict(
        index=sha(a.data / "index.json"),
        checkpoint=digest,
        evaluator=sha(Path(__file__)),
        target="Registered four-exposure Sony measurements with residual sensor noise and possible motion",
        observation="Remosaicked original camera channels plus fresh Poisson/Gaussian noise and 14-bit rounding",
        scene_balanced_linear_srgb_db=means,
        rows=result,
    )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(means, flush=True)


if __name__ == "__main__":
    main()
