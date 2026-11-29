"""Test input-only exposure calibration on Corpus 100k and native GFX crops."""

import itertools
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from demosaic.cfa import color_indices, malvar, mosaic, pack
from demosaic.color import render
from demosaic.experiments.artifacts import checked, read_json, reference, write_json
from demosaic.inference import load_checkpoint
from demosaic.io import read_raw
from demosaic.scene_data import observe_scene, sample_scene_recipe

STUDY = "scene-exposure-v1"
OUT = Path("docs/results") / STUDY
IMAGES = Path("docs/images") / STUDY
PLAN = Path(".cache/trunk-geometry/data.json")
PRIOR = Path("docs/results/v120-tensorrt-v1/corpus-native.json")
SCALES = (1.0, 0.5, 2.0)
# Convex grid includes each single exposure and the unmodified parent.
MIX = (
    torch.tensor(
        [(a, b, 4 - a - b) for a in range(4, -1, -1) for b in range(4 - a, -1, -1)],
        dtype=torch.float32,
    )
    / 4
)


def forward_views(model, packed, colors, wb, matrix, shot, read):
    batch = packed.shape[0]
    result = []
    for scale in SCALES:
        noisy = packed.cuda() * scale
        model.set_noise(shot * scale, read * scale**2)
        variance = noisy.clamp_min(0) * (shot * scale) + read * scale**2
        with torch.autocast("cuda", dtype=torch.float16):
            rgb = model(
                noisy,
                variance,
                colors.cuda()[None].expand(batch, -1),
                wb.cuda()[None].expand(batch, -1),
                matrix.cuda()[None].expand(batch, -1, -1),
            )
        result.append(rgb.float().cpu() / scale)
    return torch.stack(result)


def withheld(patches):
    """Each phase gets one held site per 4x4 packed block with disjoint neighbours."""
    _b, _, h, w = patches.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    mask = torch.stack([((yy % 4) == i) & ((xx % 4) == (3 - i)) for i in range(4)])
    mask &= (yy >= 8) & (xx >= 8) & (yy < h - 8) & (xx < w - 8)
    neighbor = sum(patches.roll(d, axis) for axis, d in [(-2, 1), (-2, -1), (-1, 1), (-1, -1)]) / 4
    return torch.where(mask, neighbor, patches), mask


def fit(model, patches, colors, wb, matrix, shot, read):
    masked, mask = withheld(patches)
    views = forward_views(model, masked, colors, wb, matrix, shot, read)
    measured = torch.stack([mosaic(out, colors)[:, mask] for out in views])
    # Relative squared error approximates a stop loss away from black.
    # The weighting comes only from predictions made without the held samples.
    weight = (measured[0].clamp_min(0) + 1 / 256).reciprocal()
    errors = ((measured - patches[:, mask]) * weight).double().flatten(1)
    gram = errors @ errors.T / errors.shape[1]
    risks = (MIX.double() @ gram * MIX).sum(1)
    return MIX[risks.argmin()]


def exterior_centers(h, w):
    return [
        (int((w - 256) * fx) // 2 * 2, int((h - 256) * fy) // 2 * 2)
        for fx, fy in itertools.product((0.08, 0.92), (0.12, 0.88))
    ]


def patches_at(packed, coords):
    return torch.stack([packed[:, y // 2 : y // 2 + 128, x // 2 : x // 2 + 128] for x, y in coords])


def query(model, patch, exterior_mix, args):
    local_mix = fit(model, patch, *args)
    views = forward_views(model, patch, *args)[:, 0]
    return {
        "parent": views[0],
        "half": views[1],
        "double": views[2],
        "exterior": torch.einsum("s,schw->chw", exterior_mix, views),
        "local": torch.einsum("s,schw->chw", local_mix, views),
    }, local_mix


def display(rgb, wb, matrix, gain):
    return (
        render(rgb[None] * gain, wb[None], matrix[None])[0]
        .permute(1, 2, 0)
        .mul(255)
        .round()
        .byte()
        .numpy()
    )


def board(name, panels):
    canvas = Image.new("RGB", (168 * len(panels) + 8, 192), "#eff1f4")
    draw = ImageDraw.Draw(canvas)
    for i, (label, pixels) in enumerate(panels):
        assert pixels.shape == (160, 160, 3)
        x = 8 + 168 * i
        draw.text((x, 5), label, fill="#172132")
        canvas.paste(Image.fromarray(pixels), (x, 24))
    canvas.save(IMAGES / (name + ".png"))


def metrics(q, gt, wb, matrix, gain):
    def luma(v):
        rgb = torch.einsum("ij,jhw->ihw", matrix, v * wb[:, None, None])
        return torch.einsum("c,chw->hw", torch.tensor([0.2126, 0.7152, 0.0722]), rgb)

    def stops(v):
        return (luma(v).clamp_min(0) + 1 / 4096).log2()

    delta = (stops(q) - stops(gt))[16:-16, 16:-16]
    err = (
        render(q[None] * gain, wb[None], matrix[None])
        - render(gt[None] * gain, wb[None], matrix[None])
    )[..., 16:-16, 16:-16]
    return {
        "psnr": float(-10 * err.square().mean().log10()),
        "stops": float(delta.abs().mean()),
        "coarse_stop_rms": float(F.avg_pool2d(delta[None, None], 16, 16).square().mean().sqrt()),
    }


def photo_cases(model):
    rows = []
    for i, case in enumerate(read_json(PLAN)["groups"]["confirmation"][:32]):
        x, y, w, h = case["xywh"]
        clean = np.load(checked(case["clean"]), mmap_mode="r")
        clean = (
            torch.from_numpy(clean[y : y + h, x : x + w].astype("float32")).permute(2, 0, 1) / 65535
        )
        for exposure in (1 / 8, 1.0):
            recipe = replace(
                sample_scene_recipe(2026112904 + int(case["photo"]["id"][:8], 16)),
                exposure=exposure,
                shot=0.00128,
                read=6.5536e-6,
                black=0.03,
            )
            obs = observe_scene(clean, recipe)
            args = (obs.colors, obs.wb, obs.matrix, recipe.shot, recipe.read)
            centers = exterior_centers(h, w)
            ext = fit(model, patches_at(obs.packed, centers), *args)
            cx, cy = (w - 256) // 4 * 2, (h - 256) // 4 * 2
            patch = patches_at(obs.packed, [(cx, cy)])
            outs, loc = query(model, patch, ext, args)
            gt = obs.target[:, cy : cy + 256, cx : cx + 256]
            scores = {k: metrics(q, gt, obs.wb, obs.matrix, 1 / exposure) for k, q in outs.items()}
            rows.append(
                {
                    "id": case["photo"]["id"],
                    "canvas": case["xywh"],
                    "query": [cx, cy, 256, 256],
                    "clean": case["clean"],
                    "recipe": asdict(recipe),
                    "exterior": ext.tolist(),
                    "exterior_xy": centers,
                    "local": loc.tolist(),
                    "scores": scores,
                }
            )
            if i < 2 and exposure == 1 / 8:
                noisy = malvar(patch, obs.colors, obs.wb[None])[0]
                panels = [
                    (label, display(q, obs.wb, obs.matrix, 8)[48:208, 48:208])
                    for label, q in [
                        ("Noisy Malvar", noisy),
                        ("Corpus 100k", outs["parent"]),
                        ("Exterior fit", outs["exterior"]),
                        ("Exact target", gt),
                    ]
                ]
                board("photo-" + str(i), panels)
                board("triplet-" + str(i), [panels[j] for j in (0, 2, 3)])
        print("photo", i + 1, flush=True)
    write_json(OUT / "photo.json", {"plan": reference(PLAN), "rows": rows})


def gfx(model):
    prior = read_json(PRIOR)["standing"]
    main = read_json("configs/gfx-qualitative-20231231.json")
    mesh = read_json("configs/gfx-green-mesh-20231231.json")
    records = []
    for scene, path in [("main", main["noisy"]), ("mesh", checked(mesh["sources"]["noisy"]))]:
        raw, md = read_raw(path)
        raw = pack(torch.from_numpy(raw)[None, None])[0]
        h, w = raw.shape[-2:]
        centers = exterior_centers(2 * h, 2 * w)
        colors, wb, mat = (
            color_indices(md.pattern),
            torch.tensor(md.white_balance),
            torch.tensor(md.camera_to_srgb),
        )
        weights = {}
        source = reference(path)
        for case in [row for row in prior if row["id"].startswith(scene)]:
            noise = case["noise"]
            args = (colors, wb, mat, noise["shot"], noise["read"])
            if args[-2:] not in weights:
                weights[args[-2:]] = fit(model, patches_at(raw, centers), *args)
            ext = weights[args[-2:]]
            x, y, w, h = case["box"]
            cx, cy = (x - 48) // 2 * 2, (y - 48) // 2 * 2
            patch = patches_at(raw, [(cx, cy)])
            outs, loc = query(model, patch, ext, args)
            a = np.asarray(Image.open(checked(case["board"]["image"])))
            refs = []
            for panel in case["board"]["panels"][3:]:
                px, py, pw, ph = panel["png_xywh"]
                refs.append((panel["name"], a[py : py + ph, px : px + pw]))
            noisy = malvar(patch, colors, wb[None])[0]
            panels = [
                (
                    label,
                    display(q, wb, mat, case["display_exposure"])[
                        y - cy : y - cy + h, x - cx : x - cx + w
                    ],
                )
                for label, q in [
                    ("Noisy Malvar", noisy),
                    ("Corpus 100k", outs["parent"]),
                    ("Half-scale", outs["half"]),
                    ("Double-scale", outs["double"]),
                    ("Exterior fit", outs["exterior"]),
                    ("Local fit", outs["local"]),
                ]
            ]
            board(case["id"], panels + refs)
            records.append(
                {
                    "id": case["id"],
                    "source": source,
                    "roi": case["box"],
                    "query": [cx, cy, 256, 256],
                    "exterior_xy": centers,
                    "noise": noise,
                    "display": case["display_exposure"],
                    "exterior": ext.tolist(),
                    "local": loc.tolist(),
                    "references": case["board"],
                }
            )
        del raw
    write_json(OUT / "gfx.json", {"prior": reference(PRIOR), "rows": records})


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    ck = read_json(PRIOR)["checkpoint"]
    model, state = load_checkpoint(ck["path"], "cuda")
    assert "ema" in state and state["loaded_sha256"] == ck["sha256"]
    model.eval()
    del state
    gfx(model)
    photo_cases(model)


if __name__ == "__main__":
    main()
