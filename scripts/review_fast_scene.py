"""Reproduce the Corpus speed-profile comparisons using the cached, held-out inputs."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import probe_smooth_raw as pilot
import tifffile
import torch
from PIL import Image

from demosaic.cfa import malvar, unpack
from demosaic.experiments.artifacts import checked, read_json, reference, write_json
from demosaic.fast_scene import restore_fast_scene
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.scene_data import SceneRecipe, observe_scene
from demosaic.scene_plane import detail_context, restore_scene_detail
from demosaic.trt_inference import prepare_tensorrt

PRIOR = Path("docs/results/scene-detail-v2")
CHECKPOINT = read_json("configs/current-model.json")["checkpoint"]
SENSOR = (8746, 11662)


def load_model(plans, fast):
    model, state = load_checkpoint(
        checked(CHECKPOINT), "cuda", tiled_inference=True, defer_frozen_dino=fast
    )
    options = {
        "tile": 1152 if fast else 512,
        "batch_size": 1 if fast else 4,
        "precision": "float16",
    }
    prepare_tensorrt(model, state, plans, **options, adaptive_preview=fast, fp16_encoder=fast)
    return model, {**options, "overlap": 64, "device": "cuda", "fused_vst": True}


def source_pixels(row, index):
    if row["kind"] == "photo":
        x, y, w, h = row["canvas"]
        data = np.load(checked(row["source"]), mmap_mode="r")[y : y + h, x : x + w]
        return torch.from_numpy(data.astype(np.float32) / 65535).permute(2, 0, 1)
    clean = pilot.fixture(row["kind"], index + 96)
    if row["kind"] == "mesh":
        clean[:, 397:410] = 0.061
    return clean


def crop(q, roi):
    x, y, w, h = roi
    return q[:, y : y + h, x : x + w]


def mesh_response(pred, gt, roi, index):
    x, y, _, _ = roi
    yy, xx = np.mgrid[y + 16 : y + 144, x + 16 : x + 144]
    f = 0.09 + 0.001 * (index % 9)
    strong = np.cos(2 * np.pi * (f * xx + 0.069 * yy) + index)
    weak = np.cos(2 * np.pi * ((f + 0.015) * xx - 0.071 * yy) - index)
    design = np.stack((np.ones_like(weak), xx, yy, strong, weak), -1)
    radius = (xx - 368) ** 2 + (yy - 383) ** 2
    result = {}
    for name, mask in (
        ("intact", radius > (28 + index % 8) ** 2),
        ("gap", radius < (18 + index % 8) ** 2),
    ):
        mask &= (yy < 394) | (yy > 413)
        fit = np.linalg.pinv(design[mask])[-1]
        truth = fit @ gt[1, 16:-16, 16:-16].numpy()[mask]
        measured = fit @ pred[1, 16:-16, 16:-16].numpy()[mask]
        result[name + "_error_dn16"] = float(abs(measured - truth) * 65535)
        if name == "intact":
            result["weak_response"] = float(measured / truth)
    return result


def photos(args):
    model, options = load_model(args.plans, True)
    records = []
    for n, row in enumerate(read_json(PRIOR / "scores.json")["rows"]):
        index = n // 4
        recipe = SceneRecipe(**row["recipe"])
        obs = observe_scene(source_pixels(row, index), recipe)
        raw = unpack(obs.packed[None])[0, 0]
        result, policy = restore_fast_scene(
            model,
            raw,
            obs.colors,
            shot=recipe.shot,
            read=recipe.read,
            wb=obs.wb,
            matrix=obs.matrix,
            roi=row["roi"],
            **options,
        )
        gt = crop(obs.target, row["roi"])
        score = exposure.metrics(result, gt, obs.wb, obs.matrix, row["display"])
        if row["kind"] == "mesh":
            score.update(mesh_response(result, gt, row["roi"], index + 96))
        if index < 2:
            noisy = crop(malvar(obs.packed[None], obs.colors, obs.wb[None])[0], row["roi"])
            panels = [
                (label, exposure.display(q, obs.wb, obs.matrix, row["display"]))
                for label, q in [
                    ("Noisy Malvar", noisy),
                    ("Fast Corpus", result),
                    ("Exact target", gt),
                ]
            ]
            exposure.board(f"{row['kind']}-{index}-triplet", panels)
        records.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "id",
                        "kind",
                        "credit",
                        "canvas",
                        "source",
                        "recipe",
                        "roi",
                        "display",
                    )
                },
                "scores": {**row["scores"], "fast": score},
                "scale_regions": {
                    s: g["regions"] for s, g in policy["fast_scene_detail"]["groups"].items()
                },
            }
        )
    return {
        "checkpoint": CHECKPOINT,
        "matched_scores": reference(PRIOR / "scores.json"),
        "rows": records,
    }


def photo_sheet(args):
    # One camera and one global allocation across the same area as the real GFX.
    rows = [row for row in read_json(PRIOR / "scores.json")["rows"] if row["kind"] == "photo"]
    camera = SceneRecipe(**rows[0]["recipe"])
    raw = torch.empty(SENSOR)
    scenes = []
    for index, row in enumerate(rows):
        recipe = replace(camera, noise_seed=row["recipe"]["noise_seed"])
        obs = observe_scene(source_pixels(row, index), recipe)
        mosaic = unpack(obs.packed[None])[0, 0]
        scenes.append((obs, mosaic))
    # Repeat the 32 canvases to fill the frame. Only one full interior placement per source scores.
    records = {}
    for iy, y in enumerate(range(0, SENSOR[0], 768)):
        for ix, x in enumerate(range(0, SENSOR[1], 768)):
            index = (iy * 7 + ix) % len(rows)
            obs, mosaic = scenes[index]
            cell = raw[y : y + 768, x : x + 768]
            cell.copy_(mosaic[: cell.shape[0], : cell.shape[1]])
            if cell.shape == (768, 768) and index not in records:
                row = rows[index]
                cx, cy, w, h = row["roi"]
                records[index] = {
                    "id": row["id"],
                    "credit": row["credit"],
                    "source": row["source"],
                    "canvas": row["canvas"],
                    "source_roi": row["roi"],
                    "roi": [x + cx, y + cy, w, h],
                    "recipe": asdict(obs.recipe),
                    "display": row["display"],
                    "scores": {},
                }
    assert len(records) == len(scenes)
    packed = (
        raw.reshape(SENSOR[0] // 2, 2, SENSOR[1] // 2, 2)
        .permute(1, 3, 0, 2)
        .reshape(4, SENSOR[0] // 2, SENSOR[1] // 2)
        .numpy()
    )
    samples = {}
    for fast in (False, True):
        model, opts = load_model(args.plans, fast)
        wb, mat, colors = scenes[0][0].wb, scenes[0][0].matrix, scenes[0][0].colors
        method = restore_fast_scene if fast else restore_tiled
        out, stats = method(
            model, raw, colors, shot=camera.shot, read=camera.read, wb=wb, matrix=mat, **opts
        )
        for index, r in records.items():
            box = r["roi"]
            obs = scenes[index][0]
            truth = crop(obs.target, r["source_roi"])
            if fast:
                restored = crop(out, box)
            else:
                extent = detail_context(box, raw.shape)
                image, _ = restore_scene_detail(
                    crop(out, extent).numpy(),
                    packed,
                    colors.tolist(),
                    extent,
                    box,
                    shot=camera.shot,
                    read=camera.read,
                    wb=wb.numpy(),
                    matrix=mat.numpy(),
                )
                restored = torch.from_numpy(image)
            label = "fast" if fast else "scene_detail"
            r["scores"][label] = exposure.metrics(restored, truth, wb, mat, r["display"])
            if index < 2:
                noisy = crop(malvar(obs.packed[None], colors, wb[None])[0], r["source_roi"])
                panels = samples.setdefault(index, {})
                for method_name, q in ((label, restored), ("noisy", noisy), ("gt", truth)):
                    panels[method_name] = exposure.display(q, wb, mat, r["display"])
        del out, model
    for index, p in samples.items():
        exposure.board(
            f"sheet-{index}",
            [
                (label, p[k])
                for k, label in (
                    ("noisy", "Noisy Malvar"),
                    ("scene_detail", "Scene detail"),
                    ("fast", "Fast Corpus"),
                    ("gt", "Exact target"),
                )
            ],
        )
    return {
        "checkpoint": CHECKPOINT,
        "shape": SENSOR,
        "placement": "768 square, index=(7*row+column)%32",
        "scale_regions": {s: g["regions"] for s, g in stats["fast_scene_detail"]["groups"].items()},
        "rows": [records[i] for i in range(len(scenes))],
    }


def gfx(args):
    previous = read_json(PRIOR / "publication.json")["studies"]["scene-detail-v2"]["boards"]
    prior_boards = {Path(binding["path"]).stem: binding for binding in previous}
    records = []
    for row in read_json(PRIOR / "gfx.json")["rows"]:
        key = row["id"]
        name = "main" if key.startswith("main-") else "cab" if "nominal" in key else "transferred"
        path = args.exports / (name + ".tif")
        run = read_json(path.with_suffix(".json"))
        assert run["checkpoint_sha256"] == CHECKPOINT["sha256"] and np.isclose(
            run["shot"], row["shot"], rtol=1e-9, atol=0
        )
        assert np.isclose(run["read"], row["read"], rtol=1e-9, atol=0)
        assert Path(run["input"]).resolve() == Path(row["source"]["path"]).resolve()
        md = run["raw_metadata"]
        assert md["flip"] == 0 and run["linear_headroom"] == 1
        x, y, w, h = row["roi"]
        frame = tifffile.memmap(path, mode="r")
        assert frame.shape == (*SENSOR, 3) and frame.dtype == np.uint16
        rgb = torch.from_numpy(frame[y : y + h, x : x + w].astype(np.float32) / 65535).permute(
            2, 0, 1
        )
        pixels = exposure.display(
            rgb,
            torch.tensor(md["white_balance"]),
            torch.tensor(md["camera_to_srgb"]),
            row["display"],
        )
        prior_board = checked(prior_boards[key])
        prior = np.asarray(Image.open(prior_board))
        names = [
            "Noisy Malvar",
            "Corpus 100k",
            "Scene detail",
            *[p["name"] for p in row["input_board"]["panels"][3:]],
        ]
        panels = [
            (label, prior[24:184, 8 + 168 * i : 168 + 168 * i]) for i, label in enumerate(names)
        ]
        panels.insert(3, ("Fast Corpus", pixels))
        exposure.board(key, panels)
        records.append(
            {
                **{k: row[k] for k in ("id", "source", "roi", "display", "shot", "read")},
                "previous_board": reference(prior_board),
                "export": name,
                "sidecar": reference(path.with_suffix(".json")),
                "panels": [label for label, _ in panels],
                "board": reference(exposure.IMAGES / (key + ".png")),
            }
        )
    return {
        "checkpoint": CHECKPOINT,
        "geometry": "Native 160px squares at x=8+168*i, y=24",
        "main_config": reference("configs/gfx-qualitative-20231231.json"),
        "cab_config": reference("configs/gfx-green-mesh-20231231.json"),
        "rows": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("photos", "sheet", "gfx"))
    parser.add_argument("--plans", type=Path, default=Path(".cache/v120-trt-v1/plans"))
    parser.add_argument(
        "--exports", type=Path, default=Path("/mnt/external/demosaic/fast-scene-102/verified")
    )
    parser.add_argument("--output", type=Path, default=Path(".cache/fast-scene-review"))
    args = parser.parse_args()
    exposure.IMAGES = args.output / "images"
    exposure.IMAGES.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with torch.inference_mode():
        data = {"photos": photos, "sheet": photo_sheet, "gfx": gfx}[args.study](args)
    write_json(args.output / (args.study + ".json"), data, replace=True)


if __name__ == "__main__":
    main()
