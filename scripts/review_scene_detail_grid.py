"""Full-grid Corpus 100k comparisons on protected RAFs and held-out scenes."""

import argparse
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import probe_smooth_raw as pilot
import tifffile
import torch
from PIL import Image

from demosaic.cfa import color_indices, malvar, pack, unpack
from demosaic.experiments.artifacts import checked, read_json, reference, write_json
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.io import read_raw
from demosaic.scene_data import observe_scene, sample_scene_recipe
from demosaic.scene_plane import detail_context, restore_scene_detail
from demosaic.trt_inference import prepare_tensorrt

OUT = Path(".cache/scene-detail-review-v2")
IMAGES = OUT / "images"


def run(model, raw, packed, box, colors, wb, matrix, shot, read):
    extent = detail_context(box, raw.shape)
    parent, _ = restore_tiled(
        model,
        raw,
        colors,
        roi=extent,
        shot=shot,
        read=read,
        wb=wb,
        matrix=matrix,
        device="cuda",
        tile=512,
        overlap=64,
        batch_size=4,
        precision="float16",
        fused_vst=True,
    )
    t = time.perf_counter()
    out, stats = restore_scene_detail(
        parent.numpy(),
        packed.numpy(),
        colors.tolist(),
        extent,
        box,
        shot=shot,
        read=read,
        wb=wb.numpy(),
        matrix=matrix.numpy(),
    )
    a, b = box[0] - extent[0], box[1] - extent[1]
    stats["seconds"] = time.perf_counter() - t
    return parent[:, b : b + box[3], a : a + box[2]], torch.from_numpy(out), stats


def gfx(model, full_path):
    cases = read_json(exposure.PRIOR)["standing"]
    rows = []
    for scene, path in [
        ("main", read_json("configs/gfx-qualitative-20231231.json")["noisy"]),
        ("mesh", checked(read_json("configs/gfx-green-mesh-20231231.json")["sources"]["noisy"])),
    ]:
        raw, md = read_raw(path)
        packed = pack(torch.from_numpy(raw)[None, None])[0]
        source = reference(path)
        wb, mat = torch.tensor(md.white_balance), torch.tensor(md.camera_to_srgb)
        for r in [k for k in cases if k["id"].startswith(scene)]:
            parent, out, stats = run(
                model,
                raw,
                packed,
                r["box"],
                color_indices(md.pattern),
                wb,
                mat,
                r["noise"]["shot"],
                r["noise"]["read"],
            )
            codes = out.clamp(0, 1).mul(65535).round().permute(1, 2, 0).numpy().astype(np.uint16)
            full_match = None
            if full_path is not None and r["id"].startswith("mesh-nominal"):
                x, y, w, h = r["box"]
                full = tifffile.memmap(full_path, mode="r")
                np.testing.assert_array_equal(full[y : y + h, x : x + w], codes)
                full_match = full.size
            old = np.array(Image.open(checked(r["board"]["image"])))
            orig = [
                (p["name"], old[y : y + h, x : x + w])
                for p in r["board"]["panels"]
                for x, y, w, h in [p["png_xywh"]]
            ]
            comp = [
                (label, exposure.display(q, wb, mat, r["display_exposure"]))
                for label, q in [("Corpus 100k", parent), ("Scene detail", out)]
            ]
            panels = [orig[0], *comp, *orig[3:]]
            exposure.board(r["id"], panels)
            if r["id"] == "mesh-nominal-fine-green-mesh-right":
                exposure.board("cab-readme", panels[:4])

            def detrended(q):
                yy, xx = np.mgrid[: q.shape[1], : q.shape[2]]
                fit = np.stack([np.ones_like(xx), xx, yy], axis=-1).reshape(-1, 3)
                from scipy.ndimage import gaussian_filter

                band = gaussian_filter(q[1].numpy(), 4).ravel()
                return float(
                    np.sqrt(np.mean((band - fit @ np.linalg.lstsq(fit, band, rcond=None)[0]) ** 2))
                    * 65535
                )

            rows.append(
                {
                    "id": r["id"],
                    "source": source,
                    "input_board": r["board"],
                    "roi": r["box"],
                    "display": r["display_exposure"],
                    "shot": r["noise"]["shot"],
                    "read": r["noise"]["read"],
                    "stats": stats,
                    "detrended_green_rms_dn16": [detrended(q) for q in (parent, out)],
                    "full_frame_samples": full_match,
                    "rms_change_dn16": float((out - parent).square().mean().sqrt() * 65535),
                }
            )
    write_json(
        OUT / "gfx.json",
        {"rows": rows, "full_cli_output": reference(full_path) if full_path is not None else None},
        replace=True,
    )


def photos(model, fresh=False):
    rows = []
    plan = read_json(exposure.PLAN)
    cases = (
        fresh_cases(plan)
        if fresh
        else plan["groups"]["development"] + plan["groups"]["large_native"]
    )
    for i, c in enumerate(cases):
        x, y, w, h = c["xywh"]
        sx = x + (w - 768) // 4 * 2
        sy = y + (h - 768) // 4 * 2
        arr = np.load(checked(c["clean"]), mmap_mode="r")
        rgb = (
            torch.from_numpy(arr[sy : sy + 768, sx : sx + 768].astype("float32")).permute(2, 0, 1)
            / 65535
        )
        for kind in ("photo", "wall", "cloud", "mesh"):
            gain = 8 if kind == "photo" else 4
            rec = replace(
                sample_scene_recipe(
                    (2026112943 if fresh else 2026112919) + int(c["photo"]["id"][:8], 16)
                ),
                exposure=1 / gain,
                shot=0.00128,
                read=6.5536e-6,
                black=0.03,
            )
            target = rgb if kind == "photo" else pilot.fixture(kind, i + (96 if fresh else 32))
            if kind == "mesh":
                # Occluding rail and absence of the weak family inside the disk
                # provide local discontinuities independent of tile placement.
                target[:, 397:410] = 0.061
            obs = observe_scene(target, rec)
            box = (286 + (13 * i) % 65, 295 + (19 * i) % 57, 160, 160)
            cx, cy, w, h = box
            a, b, stats = run(
                model,
                unpack(obs.packed[None])[0, 0],
                obs.packed,
                box,
                obs.colors,
                obs.wb,
                obs.matrix,
                rec.shot,
                rec.read,
            )
            gt = obs.target[:, cy : cy + h, cx : cx + w]
            scores = {
                k: exposure.metrics(q, gt, obs.wb, obs.matrix, gain)
                for k, q in [("parent", a), ("grid", b)]
            }
            if kind == "mesh":
                yy, xx = np.mgrid[cy + 16 : cy + 144, cx + 16 : cx + 144]
                j = i + (96 if fresh else 32)
                fx = 0.09 + 0.001 * (j % 9)
                strong = np.cos(2 * np.pi * (fx * xx + 0.069 * yy) + j)
                weak = np.cos(2 * np.pi * ((fx + 0.015) * xx - 0.071 * yy) - j)
                d2 = (xx - 368) ** 2 + (yy - 383) ** 2
                design = np.stack((np.ones_like(weak), xx, yy, strong, weak), axis=-1)
                for label, mask in [
                    ("intact", d2 > (28 + j % 8) ** 2),
                    ("gap", d2 < (18 + j % 8) ** 2),
                ]:
                    mask &= (yy < 394) | (yy > 413)
                    coef = np.linalg.pinv(design[mask])[-1]
                    truth = coef @ gt[1, 16:-16, 16:-16].numpy()[mask]
                    for k, q in [("parent", a), ("grid", b)]:
                        pred = coef @ q[1, 16:-16, 16:-16].numpy()[mask]
                        scores[k][label + "_error_dn16"] = float(abs(pred - truth) * 65535)
                        if label == "intact":
                            scores[k]["weak_response"] = float(pred / truth)
            rows.append(
                {
                    "id": c["photo"]["id"],
                    "credit": {
                        k: c["photo"][k] for k in ("author", "page_url", "license", "title")
                    },
                    "kind": kind,
                    "source": c["clean"] if kind == "photo" else None,
                    "canvas": [sx, sy, 768, 768] if kind == "photo" else [0, 0, 768, 768],
                    "roi": box,
                    "recipe": asdict(rec),
                    "display": gain,
                    "scores": scores,
                    "stats": stats,
                }
            )
            if i < 2:
                noisy = malvar(obs.packed[None], obs.colors, obs.wb[None])[
                    0, :, cy : cy + h, cx : cx + w
                ]
                panels = [
                    (label, exposure.display(q, obs.wb, obs.matrix, gain))
                    for label, q in [
                        ("Noisy Malvar", noisy),
                        ("Corpus 100k", a),
                        ("Scene detail", b),
                        ("Exact target", gt),
                    ]
                ]
                exposure.board(f"{kind}-{i}", panels)
                exposure.board(f"{kind}-{i}-triplet", [panels[v] for v in (0, 2, 3)])
        print(i + 1, flush=True)
    write_json(OUT / "scores.json", {"plan": reference(exposure.PLAN), "rows": rows}, replace=True)


def fresh_cases(plan):
    import hashlib
    import json

    previous = [row for group in plan["groups"].values() for row in group]
    excluded_ids = {c["photo"]["id"] for c in previous}
    excluded_hashes = {c["photo"]["cache_sha256"] for c in previous}
    for line in checked(plan["training"]).open():
        row = json.loads(line)
        excluded_ids.add(row["id"])
        excluded_hashes.add(row["cache_sha256"])
    first = read_json("docs/results/scene-detail-v1/scores.json")["rows"]
    excluded_ids.update(r["id"] for r in first)
    excluded_hashes.update(r["source"]["sha256"] for r in first if r["source"])
    candidates = []
    for line in checked(plan["source"]).open():
        row = json.loads(line)
        if (
            row["split"] == "test"
            and min(row["shape"][:2]) >= 768
            and row["id"] not in excluded_ids
            and row["cache_sha256"] not in excluded_hashes
        ):
            candidates.append(row)
    selected = []
    for row in sorted(
        candidates,
        key=lambda r: hashlib.sha256(("scene-detail-final-20261129/" + r["id"]).encode()).digest(),
    ):
        if row["cache_sha256"] in excluded_hashes:
            continue
        h, w = row["shape"][:2]
        selected.append(
            {
                "photo": row,
                "clean": {"path": row["cache"], "sha256": row["cache_sha256"]},
                "xywh": [(w - 768) // 4 * 2, (h - 768) // 4 * 2, 768, 768],
            }
        )
        excluded_hashes.add(row["cache_sha256"])
        if len(selected) == 32:
            break
    assert len(selected) == 32
    return selected


def cameras(model):
    gallery = read_json("docs/results/sensor-roi-v1/gallery.json")["captures"]
    rows = []
    for camera, record in gallery.items():
        raw, md = read_raw(checked(record["source"]))
        packed = pack(torch.from_numpy(raw)[None, None])[0]
        colors = color_indices(md.pattern)
        wb, mat = torch.tensor(md.white_balance), torch.tensor(md.camera_to_srgb)
        for region in record["regions"]:
            box = region["roi_sensor"]
            noise = record["noise"]
            a, b, stats = run(model, raw, packed, box, colors, wb, mat, **noise)
            # Retain the old noisy panel rather than using a new demosaic context.
            src = record["boards"]["exports"]
            idx = record["regions"].index(region)
            px, py, pw, ph = src["rows"][idx][0]["xywh"]
            noisy = np.asarray(Image.open(checked(src["board"])))[py : py + ph, px : px + pw]
            exposure.board(
                camera + "-" + region["region"],
                [
                    ("Noisy Malvar", noisy),
                    ("Corpus 100k", exposure.display(a, wb, mat, record["display"])),
                    ("Scene detail", exposure.display(b, wb, mat, record["display"])),
                ],
            )
            rows.append(
                {
                    "camera": camera,
                    "region": region["region"],
                    "roi": box,
                    "source": record["source"],
                    "display": record["display"],
                    "noise": noise,
                    "stats": stats,
                    "rms_change_dn16": float((a - b).square().mean().sqrt() * 65535),
                }
            )
    write_json(
        OUT / "cameras.json",
        {"source": reference("docs/results/sensor-roi-v1/gallery.json"), "rows": rows},
        replace=True,
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("photos", "cameras", "gfx"))
    parser.add_argument(
        "--full-tiff", type=Path, help="Verify both nominal cab ROIs against a full export."
    )
    args = parser.parse_args()
    if args.full_tiff is not None and args.panel != "gfx":
        parser.error("--full-tiff requires the gfx panel")
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    exposure.IMAGES = IMAGES
    ck = read_json(exposure.PRIOR)["checkpoint"]
    model, state = load_checkpoint(ck["path"], "cuda", tiled_inference=True)
    assert "ema" in state and state["loaded_sha256"] == ck["sha256"]
    prepare_tensorrt(
        model, state, ".cache/v120-trt-v1/plans", tile=512, batch_size=4, precision="float16"
    )
    if args.panel == "photos":
        photos(model.eval(), fresh=True)
    elif args.panel == "cameras":
        cameras(model.eval())
    else:
        gfx(model.eval(), args.full_tiff)


if __name__ == "__main__":
    main()
