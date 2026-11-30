"""Replay the 102 MP allocated photo sheet at native CFA density for packed engines."""

import argparse
import json
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import torch
from PIL import Image
from review_fast_scene import SENSOR, crop

from demosaic.cfa import malvar, unpack
from demosaic.experiments.artifacts import checked, reference
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.scene_data import SceneRecipe, observe_scene
from demosaic.trt_inference import prepare_tensorrt


def main(args):
    restore = restore_tiled
    if args.mesh_carriers:
        from demosaic.bounded_mesh import restore_with_mesh

        restore = restore_with_mesh
    source = Path("docs/results/fast-scene-102-v1/sheet.json")
    rows = json.loads(source.read_text())["rows"]
    scenes = []
    for row in rows:
        a, b, w, h = row["canvas"]
        rgb = np.load(checked(row["source"]), mmap_mode="r")[b : b + h, a : a + w]
        obs = observe_scene(
            torch.from_numpy(rgb.astype("float32") / 65535).permute(2, 0, 1),
            SceneRecipe(**row["recipe"]),
        )
        scenes.append((obs, unpack(obs.packed[None])[0, 0]))
    raw = torch.empty(SENSOR)
    for iy, y in enumerate(range(0, SENSOR[0], 768)):
        for ix, x in enumerate(range(0, SENSOR[1], 768)):
            _, patch = scenes[(iy * 7 + ix) % len(scenes)]
            area = raw[y : y + 768, x : x + 768]
            area.copy_(patch[: area.shape[0], : area.shape[1]])
    obs = scenes[0][0]
    model, state = load_checkpoint(args.checkpoint, "cuda")
    binding = state["loaded_sha256"]
    if args.native_grid and not args.native_rgb:
        raise ValueError("A custom native grid requires --native-rgb")
    tile, overlap = (args.native_grid or (1152, 64)) if args.native_rgb else (1024, 32)
    prepare_tensorrt(
        model,
        state,
        args.plans,
        tile=tile,
        batch_size=1,
        precision="float16",
        fp16_encoder=args.native_rgb,
        adaptive_preview=args.native_rgb,
        mixed_output=args.trt_mixed_output,
    )
    del state
    frame, stats = restore(
        model,
        raw,
        obs.colors,
        shot=obs.recipe.shot,
        read=obs.recipe.read,
        wb=obs.wb,
        matrix=obs.matrix,
        tile=tile,
        overlap=overlap,
        fused_vst=args.native_rgb,
        flat_shading=args.flat_shading,
        feather_overlap=args.feather_overlap,
        residual_grain=args.residual_grain,
        trt_preview_limit=args.trt_preview_limit,
        packed_guide_size=args.guide_size,
        batch_size=1,
        device="cuda",
        precision="float16",
    )
    exposure.IMAGES = args.out / "images"
    exposure.IMAGES.mkdir(exist_ok=True, parents=True)
    results = []
    for i, (row, (scene, patch)) in enumerate(zip(rows, scenes, strict=True)):
        rx, ry, w, h = row["roi"]
        sx, sy, _, _ = row["source_roi"]
        if not torch.equal(raw[ry : ry + h, rx : rx + w], patch[sy : sy + h, sx : sx + w]):
            raise ValueError("Sheet placement differs from the historical control")
        pred, gt = crop(frame, row["roi"]), crop(scene.target, row["source_roi"])
        score = exposure.metrics(pred, gt, obs.wb, obs.matrix, row["display"])
        label = "native_engine" if args.native_rgb else "packed_engine"
        item = {**row, "scores": {**row["scores"], label: score}}
        if i < 2:
            noisy = crop(
                malvar(scene.packed[None], scene.colors, scene.wb[None])[0], row["source_roi"]
            )
            exposure.board(
                "sheet-" + str(i),
                [
                    (name, exposure.display(image, scene.wb, scene.matrix, row["display"]))
                    for name, image in (
                        ("Noisy Malvar", noisy),
                        (args.label, pred),
                        ("Exact target", gt),
                    )
                ],
            )
            item["triplet"] = reference(exposure.IMAGES / f"sheet-{i}.png")
            if args.native_rgb:
                control = Path(f"docs/images/fast-scene-102-v1/sheet-{i}.png")
                old = np.asarray(Image.open(control))
                panels = [
                    (name, old[24:184, 8 + j * 168 : 168 + j * 168])
                    for j, name in enumerate(
                        ("Noisy Malvar", "Scene detail", "Fast Corpus", "Exact target")
                    )
                ]
                for (_, pixels), image in zip((panels[0], panels[-1]), (noisy, gt), strict=True):
                    if not np.array_equal(
                        pixels, exposure.display(image, scene.wb, scene.matrix, row["display"])
                    ):
                        raise ValueError("Control board pixels differ from the replay")
                panels.insert(
                    3, (args.label, exposure.display(pred, scene.wb, scene.matrix, row["display"]))
                )
                exposure.board(f"sheet-{i}-comparison", panels)
                item["comparison"] = reference(exposure.IMAGES / f"sheet-{i}-comparison.png")
                item["comparison_control"] = reference(control)
        results.append(item)
    (args.out / "sheet.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": binding,
                "control": reference(source),
                "engine": stats["tensorrt" if args.native_rgb else "packed_tensorrt"],
                "shape": SENSOR,
                **(
                    {"tile": tile, "overlap": overlap, "fused_vst": True}
                    if args.native_rgb
                    else {"packed_guide_shape": stats["packed_guide_shape"]}
                ),
                "restore_seconds": stats["seconds"],
                **(
                    {"trt_preview_budget": stats["trt_preview_budget"]}
                    if args.trt_preview_limit is not None
                    else {}
                ),
                **({"flat_shading": stats["flat_shading"]} if args.flat_shading else {}),
                **(
                    {"feather_overlap_pixels": stats["feather_overlap_pixels"]}
                    if args.feather_overlap
                    else {}
                ),
                **({"residual_grain": stats["residual_grain"]} if args.residual_grain else {}),
                **({"bounded_mesh": stats["bounded_mesh"]} if args.mesh_carriers else {}),
                "rows": results,
                "means": {
                    k: float(np.mean([r["scores"][k]["psnr"] for r in results]))
                    for k in results[0]["scores"]
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--guide-size", type=int)
    p.add_argument("--flat-shading", action="store_true")
    p.add_argument("--trt-preview-limit", type=int, metavar="TILES")
    p.add_argument("--trt-mixed-output", action="store_true")
    p.add_argument("--mesh-carriers", action="store_true")
    p.add_argument("--residual-grain", action="store_true")
    p.add_argument("--feather-overlap", action="store_true")
    p.add_argument("--native-grid", nargs=2, type=int, metavar=("TILE", "OVERLAP"))
    p.add_argument(
        "--native-rgb", action="store_true", help="Use the native 1152/64 DRUNet profile"
    )
    p.add_argument("--plans", type=Path, default=Path(".cache/unfolded-research/plans"))
    torch.set_num_threads(4)
    with torch.inference_mode():
        main(p.parse_args())
