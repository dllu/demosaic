"""Replay the 102 MP allocated photo sheet at native CFA density for packed engines."""

import argparse
import json
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import torch
from review_fast_scene import SENSOR, crop

from demosaic.cfa import malvar, unpack
from demosaic.experiments.artifacts import checked, reference
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.scene_data import SceneRecipe, observe_scene
from demosaic.trt_inference import prepare_tensorrt


def main(args):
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
    prepare_tensorrt(model, state, args.plans, tile=1024, batch_size=1, precision="float16")
    del state
    frame, stats = restore_tiled(
        model,
        raw,
        obs.colors,
        shot=obs.recipe.shot,
        read=obs.recipe.read,
        wb=obs.wb,
        matrix=obs.matrix,
        tile=1024,
        overlap=32,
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
        item = {**row, "scores": {**row["scores"], "packed_engine": score}}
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
        results.append(item)
    (args.out / "sheet.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": binding,
                "control": reference(source),
                "engine": stats["packed_tensorrt"],
                "shape": SENSOR,
                "packed_guide_shape": stats["packed_guide_shape"],
                "restore_seconds": stats["seconds"],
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
    p.add_argument("--plans", type=Path, default=Path(".cache/unfolded-research/plans"))
    torch.set_num_threads(4)
    with torch.inference_mode():
        main(p.parse_args())
