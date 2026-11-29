"""Compare Corpus 100k, a RAW smooth-field estimate and a two-direction mesh refit."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

from demosaic.cfa import color_indices, malvar, pack
from demosaic.experiments.artifacts import checked, read_json, reference, write_json
from demosaic.inference import load_checkpoint
from demosaic.io import read_raw
from demosaic.mesh_carrier_fit import refine_raw_mesh_carriers
from demosaic.scene_data import observe_scene, sample_scene_recipe

STUDY = "smooth-raw-mesh-v1"
OUT = Path("docs/results") / STUDY
IMAGES = Path("docs/images") / STUDY


def blur(x, sigma):
    return gaussian_filter(x, sigma, axes=(-2, -1), mode="nearest", truncate=3)


def interpolate_phase(plane, phase):
    """Bilinearly interpolate one regularly sampled Bayer phase at its physical offset."""
    h, w = plane.shape
    result = np.empty((2 * h, 2 * w), np.float32)
    for dy in range(2):
        for dx in range(2):
            block = plane
            if dy != phase // 2:
                y = np.clip(np.arange(h) + dy - phase // 2, 0, h - 1)
                block = 0.5 * (block + block[y])
            if dx != phase % 2:
                x = np.clip(np.arange(w) + dx - phase % 2, 0, w - 1)
                block = 0.5 * (block + block[:, x])
            result[dy::2, dx::2] = block
    return result


def smooth_field(parent, packed, colors, shot, read):
    # Compare independent-noise power with locally observed band power on each
    # physical phase. Curvature and structure should veto the broad estimate.
    broad = blur(packed, 8)
    variance = np.maximum(1e-10, shot * broad.clip(min=0) + read)
    mismatch = np.zeros_like(broad)
    impulse = np.zeros((65, 65), np.float32)
    impulse[32, 32] = 1
    for sigma in (1.0, 3.0):
        band = blur(packed, sigma) - broad
        noise_power = np.square(blur(impulse, sigma) - blur(impulse, 8)).sum()
        mismatch = np.maximum(mismatch, blur(band**2 / variance, 4) / noise_power)
    strength = np.clip((3.0 - maximum_filter(mismatch.max(0), size=9)) / 1.5, 0, 1)
    weight = interpolate_phase(strength, 0)
    anchor = np.stack(
        [
            np.mean([interpolate_phase(broad[i], i) for i in range(4) if colors[i] == c], axis=0)
            for c in range(3)
        ]
    )
    # Only replace wide and medium bands. Preserve the parent's fine detail.
    return parent + weight * (anchor - blur(parent, 1.6)), weight


def evaluate(model, raw, roi, colors, wb, matrix, shot, read):
    x, y, w, h = roi
    cx, cy = (x - 176) // 2 * 2, (y - 176) // 2 * 2
    patch = raw[:, cy // 2 : cy // 2 + 256, cx // 2 : cx // 2 + 256]
    noisy = patch.cuda()[None]
    model.set_noise(shot, read)
    with torch.autocast("cuda", dtype=torch.float16):
        parent = (
            model(
                noisy,
                noisy.clamp_min(0) * shot + read,
                colors.cuda()[None],
                wb.cuda()[None],
                matrix.cuda()[None],
            )[0]
            .float()
            .cpu()
            .numpy()
        )
    smooth, weight = smooth_field(parent, patch.numpy(), colors.tolist(), shot, read)
    view = np.s_[:, y - cy : y - cy + h, x - cx : x - cx + w]
    opts = {
        "shot": shot,
        "read": read,
        "white_balance": wb.numpy(),
        "camera_to_srgb": matrix.numpy(),
    }
    base, sm = parent[view], smooth[view]
    # Same RAW scene and search rule for every ROI and control.
    mesh = refine_raw_mesh_carriers(base, raw.numpy(), colors.tolist(), roi, **opts)
    both = refine_raw_mesh_carriers(sm, raw.numpy(), colors.tolist(), roi, **opts)
    outputs = {
        k: torch.from_numpy(v)
        for k, v in [("parent", base), ("smooth", sm), ("mesh", mesh), ("composed", both)]
    }
    noisy_rgb = malvar(patch[None], colors, wb[None])[0][view]
    return outputs, noisy_rgb, float(weight[view[1:]].mean())


def render_board(name, noisy, outs, wb, matrix, display, refs):
    panels = [
        (label, exposure.display(q, wb, matrix, display))
        for label, q in [
            ("Noisy Malvar", noisy),
            ("Corpus 100k", outs["parent"]),
            ("Smooth field", outs["smooth"]),
            ("Measured wires", outs["mesh"]),
            ("Combined", outs["composed"]),
        ]
    ] + refs
    exposure.board(name, panels)
    if refs[0][0] == "Exact target":
        exposure.board(name + "-triplet", [panels[i] for i in (0, 4, 5)])


def fixture(kind, i):
    y, x = torch.meshgrid(torch.arange(768), torch.arange(768), indexing="ij")
    plane = 0.05 + 0.0015 * (i % 7) + 0.008 * x / 768 + 0.018 * y / 768
    if kind == "cloud":
        plane = plane + 0.002 * torch.cos(x / (10 + i % 8) + y / 23) * torch.cos(y / 15)
    if kind == "mesh":
        # Two optical bands with a true circular gap in the weaker family.
        fx = 0.09 + 0.001 * (i % 9)
        front = (2 * torch.pi * (fx * x + 0.069 * y) + i).cos()
        back = (2 * torch.pi * ((fx + 0.015) * x - 0.071 * y) - i).cos()
        disk = (x - 368) ** 2 + (y - 383) ** 2 < (20 + i % 8) ** 2
        plane = plane + 0.003 * front + 0.0018 * back * (~disk)
    return torch.stack((plane * 0.92, plane, plane * 0.81))


def photos(model):
    rows = []
    yy, xx = 304, 304
    roi = (xx, yy, 160, 160)
    for i, case in enumerate(read_json(exposure.PLAN)["groups"]["confirmation"][32:]):
        x, y, w, h = case["xywh"]
        sx, sy = x + (w - 768) // 4 * 2, y + (h - 768) // 4 * 2
        img = np.load(checked(case["clean"]), mmap_mode="r")
        rgb = (
            torch.from_numpy(img[sy : sy + 768, sx : sx + 768].astype("float32")).permute(2, 0, 1)
            / 65535
        )
        for kind in ("photo", "wall", "cloud", "mesh"):
            gain = 8 if kind == "photo" else 4
            rec = replace(
                sample_scene_recipe(2026112917 + int(case["photo"]["id"][:8], 16)),
                exposure=1 / gain,
                shot=0.00128,
                read=6.5536e-6,
                black=0.03,
            )
            obs = observe_scene(rgb if kind == "photo" else fixture(kind, i), rec)
            out, noisy, weight = evaluate(
                model, obs.packed, roi, obs.colors, obs.wb, obs.matrix, rec.shot, rec.read
            )
            gt = obs.target[:, yy : yy + 160, xx : xx + 160]
            scores = {k: exposure.metrics(v, gt, obs.wb, obs.matrix, gain) for k, v in out.items()}
            if kind == "mesh":
                # Measure the weak direction on the continuing section using the
                # exact known template; jointly regress front and background.
                ygrid, xgrid = np.mgrid[yy + 16 : yy + 144, xx + 16 : xx + 144]
                fx = 0.09 + 0.001 * (i % 9)
                weak = np.cos(2 * np.pi * ((fx + 0.015) * xgrid - 0.071 * ygrid) - i)
                strong = np.cos(2 * np.pi * (fx * xgrid + 0.069 * ygrid) + i)
                distance = (xgrid - 368) ** 2 + (ygrid - 383) ** 2
                design = np.stack([np.ones_like(weak), xgrid, ygrid, strong, weak], axis=-1)
                for k, v in out.items():
                    for key, mask in [
                        ("intact", distance > (28 + i % 8) ** 2),
                        ("gap", distance < (18 + i % 8) ** 2),
                    ]:
                        fit = np.linalg.pinv(design[mask])[-1]
                        response = fit @ v[1, 16:-16, 16:-16].numpy()[mask]
                        target = fit @ gt[1, 16:-16, 16:-16].numpy()[mask]
                        scores[k][key + "_green_error_dn16"] = float(abs(response - target) * 65535)
                        if key == "intact":
                            scores[k]["weak_response"] = float(response / target)
            rows.append(
                {
                    "id": case["photo"]["id"],
                    "kind": kind,
                    "source": case["clean"] if kind == "photo" else None,
                    "canvas": [sx, sy, 768, 768] if kind == "photo" else [0, 0, 768, 768],
                    "roi": roi,
                    "recipe": asdict(rec),
                    "display": gain,
                    "smooth_weight": weight,
                    "scores": scores,
                }
            )
            if i == 0 or (i == 1 and kind == "photo"):
                render_board(
                    f"{kind}-{i}",
                    noisy,
                    out,
                    obs.wb,
                    obs.matrix,
                    gain,
                    [("Exact target", exposure.display(gt, obs.wb, obs.matrix, gain))],
                )
        print(i + 1, flush=True)
    write_json(OUT / "scores.json", {"plan": reference(exposure.PLAN), "rows": rows})


def gfx(model):
    metadata = read_json(exposure.PRIOR)["standing"]
    records = []
    for scene, path in [
        ("main", read_json("configs/gfx-qualitative-20231231.json")["noisy"]),
        ("mesh", checked(read_json("configs/gfx-green-mesh-20231231.json")["sources"]["noisy"])),
    ]:
        raw, md = read_raw(path)
        raw = pack(torch.from_numpy(raw)[None, None])[0]
        colors = color_indices(md.pattern)
        wb, mat = torch.tensor(md.white_balance), torch.tensor(md.camera_to_srgb)
        for row in [v for v in metadata if v["id"].startswith(scene)]:
            noise = row["noise"]
            outs, noisy, weight = evaluate(
                model, raw, row["box"], colors, wb, mat, noise["shot"], noise["read"]
            )
            img = np.asarray(Image.open(checked(row["board"]["image"])))
            refs = [
                (p["name"], img[y : y + h, x : x + w])
                for p in row["board"]["panels"][3:]
                for x, y, w, h in [p["png_xywh"]]
            ]
            render_board(row["id"], noisy, outs, wb, mat, row["display_exposure"], refs)
            records.append(
                {
                    "id": row["id"],
                    "source": reference(path),
                    "roi": row["box"],
                    "noise": noise,
                    "display": row["display_exposure"],
                    "prior": row["board"],
                    "smooth_weight": weight,
                    "rms_change_dn16": {
                        k: float((v - outs["parent"]).square().mean().sqrt() * 65535)
                        for k, v in outs.items()
                    },
                }
            )
    write_json(OUT / "gfx.json", {"rows": records})


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    exposure.IMAGES = IMAGES
    OUT.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    ck = read_json(exposure.PRIOR)["checkpoint"]
    model, state = load_checkpoint(ck["path"], "cuda")
    assert (
        "ema" in state
        and state["loaded_sha256"]
        == ck["sha256"]
        == "87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760"
    )
    del state
    model.eval()
    gfx(model)
    photos(model)


if __name__ == "__main__":
    main()
