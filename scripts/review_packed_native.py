"""Native triplets and both standing real-photo comparisons for one checkpoint."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import torch
from PIL import Image
from review_fast_scene import crop, mesh_response, source_pixels

from demosaic.cfa import color_indices, malvar, unpack
from demosaic.experiments.artifacts import checked, reference
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.io import read_raw
from demosaic.scene_data import SceneRecipe, observe_scene

BASE = Path("docs/results/scene-detail-v2")


def main(args):
    torch.set_num_threads(4)
    exposure.IMAGES = args.out / "images"
    exposure.IMAGES.mkdir(exist_ok=True, parents=True)
    model, state = load_checkpoint(args.checkpoint, "cuda")
    binding = {"path": str(args.checkpoint.resolve()), "sha256": state["loaded_sha256"]}
    del state
    if args.flow:
        from demosaic.unfolded_flow import attach_flow

        attach_flow(model, binding["sha256"], args.flow, alpha=args.alpha, steps=args.steps)
    opts = {"tile": 512, "overlap": 64, "batch_size": 4, "precision": "float16", "device": "cuda"}
    boards = {
        Path(b["path"]).stem: b
        for b in json.loads((BASE / "publication.json").read_text())["studies"]["scene-detail-v2"][
            "boards"
        ]
    }
    inputs = defaultdict(list)
    for group in ("gfx", "cameras"):
        for row in json.loads((BASE / (group + ".json")).read_text())["rows"]:
            inputs[row["source"]["path"]].append((group, row))
    records = []
    for entries in inputs.values():
        raw, metadata = read_raw(checked(entries[0][1]["source"]))
        wb = torch.tensor(metadata.white_balance)
        mat = torch.tensor(metadata.camera_to_srgb)
        for group, row in entries:
            name = row["id"] if group == "gfx" else row["camera"] + "-" + row["region"]
            prior = boards[name]
            labels = ["Noisy Malvar", "Corpus 100k", "Scene detail"]
            if group == "gfx":
                labels += [p["name"] for p in row["input_board"]["panels"][3:]]
            view = np.asarray(Image.open(checked(prior)))
            panels = [
                (label, view[24:184, 8 + i * 168 : 168 + i * 168]) for i, label in enumerate(labels)
            ]
            noise = {k: row[k] for k in ("shot", "read")} if group == "gfx" else row["noise"]
            restored, _ = restore_tiled(
                model,
                raw,
                color_indices(metadata.pattern),
                roi=row["roi"],
                wb=wb,
                matrix=mat,
                **noise,
                **opts,
            )
            panels.insert(3, (args.label, exposure.display(restored, wb, mat, row["display"])))
            exposure.board(name, panels)
            records.append(
                {
                    "id": name,
                    "source": row["source"],
                    "roi": row["roi"],
                    "noise": noise,
                    "display": row["display"],
                    "baseline_board": prior,
                    "panels": [p[0] for p in panels],
                    "board": reference(exposure.IMAGES / (name + ".png")),
                }
            )
    photos = []
    for i, row in enumerate(json.loads((BASE / "scores.json").read_text())["rows"]):
        index = i // 4
        recipe = SceneRecipe(**row["recipe"])
        obs = observe_scene(source_pixels(row, index), recipe)
        raw = unpack(obs.packed[None])[0, 0]
        result, _ = restore_tiled(
            model,
            raw,
            obs.colors,
            roi=row["roi"],
            wb=obs.wb,
            matrix=obs.matrix,
            shot=recipe.shot,
            read=recipe.read,
            **opts,
        )
        gt = crop(obs.target, row["roi"])
        score = exposure.metrics(result, gt, obs.wb, obs.matrix, row["display"])
        if row["kind"] == "mesh":
            score.update(mesh_response(result, gt, row["roi"], index + 96))
        data = {
            k: row[k]
            for k in ("id", "credit", "kind", "source", "canvas", "roi", "recipe", "display")
        }
        if index < 2:
            noisy = crop(malvar(obs.packed[None], obs.colors, obs.wb[None])[0], row["roi"])
            name = row["kind"] + f"-{index}"
            exposure.board(
                name,
                [
                    (n, exposure.display(p, obs.wb, obs.matrix, row["display"]))
                    for n, p in (
                        ("Noisy Malvar", noisy),
                        (args.label, result),
                        ("Exact target", gt),
                    )
                ],
            )
            data["triplet"] = reference(exposure.IMAGES / (name + ".png"))
        photos.append(
            dict(
                **data,
                score=score,
                parent=row["scores"]["parent"],
                scene_detail=row["scores"]["grid"],
            )
        )
    out = {
        "checkpoint": binding,
        "weights": "EMA",
        "policy": opts,
        "flow": reference(args.flow) if args.flow else None,
        "steps": args.steps if args.flow else 0,
        "alpha": args.alpha if args.flow else 0,
        "real": records,
        "exact": photos,
    }
    (args.out / "native.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--flow", type=Path)
    p.add_argument("--alpha", type=float, default=1)
    p.add_argument("--steps", type=int, default=2)
    with torch.inference_mode():
        main(p.parse_args())
