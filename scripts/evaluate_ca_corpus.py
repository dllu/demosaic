"""Evaluate the composed CA inverse and geometric controls on held-out exact targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import bayer_crop, display, sha
from PIL import Image, ImageDraw

from demosaic.ca_component import load_component
from demosaic.ca_data import CACorpus
from demosaic.ca_edges import geometric, reconstruct_region
from demosaic.cfa import color_indices
from demosaic.inference import restore_tiled
from demosaic.lateral_ca import RadialCA
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode


class Window:
    """Keep the simulated sensor center fixed when scoring a native excerpt."""

    def __init__(self, record):
        self.field = RadialCA(**record["profile"])
        self.shape = record["sensor_hw"]
        self.origin = record["origin_xy"]

    def offset(self, x, y, shape, channel, *, inverse=False):
        return self.field.offset(
            x + self.origin[0], y + self.origin[1], self.shape, channel, inverse=inverse
        )

    def halo(self, shape):
        return self.field.halo(self.shape)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    assert sha(Path(cfg["manifest"])) == cfg["manifest_sha256"]
    corpus = CACorpus(cfg["manifest"], split="val", size=128, seed=814063)
    q, _, policy = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    component, component_sha = load_component(args.weights, policy["device"])
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in np.random.default_rng(65137).choice(len(corpus), args.count, replace=False):
        item = corpus[int(i)]
        r = item["raw"].numpy()
        cam = item["camera"]
        wb = cam["wb"]
        matrix = torch.tensor(cam["camera_inverse"]).inverse().tolist()
        noise = {k: cam[k] for k in ("shot", "read")}
        prior, _ = restore_tiled(
            q, r, color_indices(cam["pattern"]), wb=wb, matrix=matrix, **noise, **policy
        )
        roi = (16, 16, 96, 96)
        search = Window(item)
        base = torch.from_numpy(geometric(prior.numpy(), (0, 0), roi, r.shape, search))
        result = reconstruct_region(
            r, prior.numpy(), (0, 0), roi, cam["pattern"], wb, search, **noise, component=component
        )
        target = item["target"][:, 16:-16, 16:-16]
        images = {"Quality": prior[:, 16:-16, 16:-16], "Quality + geometric": base, "Joint": result}
        scores = {
            k: float(-10 * torch.log10((v - target).square().mean())) for k, v in images.items()
        }
        row = {k: v for k, v in item.items() if k not in ("raw", "target")}
        row["linear_psnr_db"] = scores
        rows.append(row)
        if len(rows) <= 2:
            noisy = bayer_crop(r, roi, wb, cam["pattern"])
            board = Image.new("RGB", (96 * 4, 120), (32, 35, 39))
            draw = ImageDraw.Draw(board)
            for col, (name, im) in enumerate(
                (("Noisy", noisy), ("Q + CA", base), ("Joint", result), ("Exact GT", target))
            ):
                draw.text((96 * col + 3, 4), name)
                board.paste(display(im, wb, matrix, 0), (96 * col, 24))
            board.save(args.output / f"target-{len(rows)}.png")
    mean = {k: float(np.mean([r["linear_psnr_db"][k] for r in rows])) for k in scores}
    report = {
        "split": "val",
        "seed": 814063,
        "selection_seed": 65137,
        "roi": [16, 16, 96, 96],
        "display_ev": 0,
        "manifest_sha256": cfg["manifest_sha256"],
        "quality_sha256": MODES["quality"].sha256,
        "component_sha256": component_sha,
        "mean_linear_psnr_db": mean,
        "rows": rows,
    }
    (args.output / "heldout.json").write_text(json.dumps(report, indent=2) + "\n")
    print(mean)


if __name__ == "__main__":
    main()
