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
    restore = restore_tiled
    if args.mesh_carriers:
        from demosaic.bounded_mesh import restore_with_mesh

        restore = restore_with_mesh
    torch.set_num_threads(4)
    exposure.IMAGES = args.out / "images"
    exposure.IMAGES.mkdir(exist_ok=True, parents=True)
    model, state = load_checkpoint(args.checkpoint, "cuda")
    binding = {"path": str(args.checkpoint.resolve()), "sha256": state["loaded_sha256"]}
    opts = {"tile": 512, "overlap": 64, "batch_size": 4, "precision": "float16", "device": "cuda"}
    if args.residual_grain:
        opts["residual_grain"] = True
    if args.feather_overlap:
        opts["feather_overlap"] = True
    if args.trt_preview_limit is not None:
        opts["trt_preview_limit"] = args.trt_preview_limit
    if args.flat_shading:
        opts["flat_shading"] = True
    if args.native_grid and not args.native_plans:
        raise ValueError("A custom native grid requires --native-plans")
    if args.native_plans:
        from demosaic.trt_inference import prepare_tensorrt

        tile, overlap = args.native_grid or (1152, 64)
        opts.update(tile=tile, overlap=overlap, batch_size=1, fused_vst=True)
        prepare_tensorrt(
            model,
            state,
            args.native_plans,
            tile=tile,
            batch_size=1,
            precision="float16",
            fp16_encoder=True,
            adaptive_preview=True,
            mixed_output=args.trt_mixed_output,
        )
    del state
    if args.flow:
        from demosaic.unfolded_flow import attach_flow

        attach_flow(model, binding["sha256"], args.flow, alpha=args.alpha, steps=args.steps)
    boards = {
        Path(b["path"]).stem: b
        for b in json.loads((BASE / "publication.json").read_text())["studies"]["scene-detail-v2"][
            "boards"
        ]
    }
    inputs = defaultdict(list)
    fast_gfx = {}
    if args.native_plans:
        fast_rows = json.loads(Path("docs/results/fast-scene-102-v1/gfx.json").read_text())["rows"]
        fast_gfx = {row["id"]: row for row in fast_rows}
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
                if fast_gfx:
                    old = fast_gfx[name]
                    if any(old[k] != row[k] for k in ("source", "roi", "shot", "read", "display")):
                        raise ValueError(
                            "Fast Corpus comparison has a different input or rendering"
                        )
                    labels = old["panels"]
                    prior = old["board"]
            view = np.asarray(Image.open(checked(prior)))
            panels = [
                (label, view[24:184, 8 + i * 168 : 168 + i * 168]) for i, label in enumerate(labels)
            ]
            noise = {k: row[k] for k in ("shot", "read")} if group == "gfx" else row["noise"]
            restored, stats = restore(
                model,
                raw,
                color_indices(metadata.pattern),
                roi=row["roi"],
                wb=wb,
                matrix=mat,
                **noise,
                **opts,
            )
            insert_at = labels.index("Fast Corpus") + 1 if "Fast Corpus" in labels else 3
            panels.insert(
                insert_at, (args.label, exposure.display(restored, wb, mat, row["display"]))
            )
            exposure.board(name, panels)
            records.append(
                {
                    "id": name,
                    "source": row["source"],
                    "roi": row["roi"],
                    "noise": noise,
                    "display": row["display"],
                    **(
                        {"trt_preview_budget": stats["trt_preview_budget"]}
                        if args.trt_preview_limit is not None
                        else {}
                    ),
                    **({"residual_grain": stats["residual_grain"]} if args.residual_grain else {}),
                    **({"bounded_mesh": stats["bounded_mesh"]} if args.mesh_carriers else {}),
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
        result, _ = restore(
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
        **({"bounded_mesh": True} if args.mesh_carriers else {}),
        "policy": opts,
        **({"mixed_output": True} if args.trt_mixed_output else {}),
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
    p.add_argument("--flat-shading", action="store_true")
    p.add_argument("--trt-preview-limit", type=int, metavar="TILES")
    p.add_argument("--trt-mixed-output", action="store_true")
    p.add_argument("--mesh-carriers", action="store_true")
    p.add_argument("--residual-grain", action="store_true")
    p.add_argument("--feather-overlap", action="store_true")
    p.add_argument("--native-grid", nargs=2, type=int, metavar=("TILE", "OVERLAP"))
    p.add_argument(
        "--native-plans", type=Path, help="Review the native 1152/64 TensorRT deployment"
    )
    p.add_argument("--alpha", type=float, default=1)
    p.add_argument("--steps", type=int, default=2)
    with torch.inference_mode():
        main(p.parse_args())
