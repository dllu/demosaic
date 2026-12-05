"""Render training-only teacher targets once. Ground truth and teacher supervision stay separate."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from unified_training_data import PhysicsBatches

from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--batches", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    banks = [Path(".cache/ca-direct-v1/bank0"), Path(".cache/unified-gat-v1/bank2")]
    pool = PhysicsBatches(banks, Path(".cache/unified-gat-v1/pairs"))
    quality = checkpoint_path("quality")
    optical = Path("src/demosaic/weights/spectral-ca-optical-joint.safetensors")
    teachers = {
        "quality": load_mode("quality", quality, mode_digest("quality"))[0],
        "optical": load_mode("spectral-ca", optical, sha(optical))[0],
    }
    files = []
    with torch.inference_mode():
        for i in range(args.batches):
            domain = (
                "native",
                "optical",
                "flat",
                "wire",
                "native",
                "field",
                "intervention",
                "native",
            )[i % 8]
            b = pool.batch(i, args.batch_size, seed=191371, material=domain)
            name = "quality" if domain in ("native", "flat") else "optical"
            net = teachers[name]
            raw = b["raw"]
            net.set_noise(float(b["shot"][0]), float(b["read"][0]))
            kw = {"lens_offsets": b["truth_field"]} if name == "optical" else {}
            # On optically shifted native examples use the optical teacher in its actual coordinates.
            if name == "quality" and b["truth_field"].abs().max().item() > 1e-4:
                name = "optical"
                net = teachers[name]
                net.set_noise(float(b["shot"][0]), float(b["read"][0]))
                kw = {"lens_offsets": b["truth_field"]}
            var = raw.clamp_min(0) * b["shot"][:, None, None, None] + b["read"][:, None, None, None]
            with torch.autocast("cuda", dtype=torch.float16):
                teacher = net(raw, var, b["colors"], b["wb"], b["matrix"], **kw)
            f = args.output / f"batch-{i:04d}.npz"
            with f.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(
                    stream,
                    **{
                        k: v.cpu().numpy()
                        for k, v in {**b, "teacher": teacher.float()}.items()
                        if isinstance(v, torch.Tensor)
                    },
                )
            os.replace(f.with_suffix(".tmp"), f)
            files.append(
                dict(path=f.name, sha256=sha(f), domain=domain, teacher=name, examples=len(raw))
            )
            if i % 16 == 15:
                print(i + 1, flush=True)
    record = dict(
        seed=191371,
        quality_sha256=sha(quality),
        optical_sha256=sha(optical),
        training_split=sha(Path("configs/ca-corpus.json")),
        code=sha(Path(__file__)),
        files=files,
    )
    (args.output / "index.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
