"""Replay the held-out ISO 6400 cab with only unusually low same-phase samples changed."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import CACHE, REGISTRY, checked, display, observation, sha
from PIL import Image
from report_fixed_qualitative import board
from scipy.ndimage import label, median_filter

from demosaic.inference import restore_tiled
from demosaic.unified_inference import camera_prior, load_unified


def specks(image):
    green = np.asarray(image)[:, :, 1].astype(float)
    local = median_filter(green, 5)
    regions, count = label(green < local - 35, structure=np.ones((3, 3)))
    centers = []
    for index in range(1, count + 1):
        yy, xx = np.where(regions == index)
        i = np.argmin((green - local)[yy, xx])
        centers.append((int(yy[i]), int(xx[i])))
    return centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--run", action="append", nargs=2, metavar=("LABEL", "CHECKPOINT"), required=True
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text())
    scene = registry["scenes"]["cab"]
    source = registry["sources"][scene["input"]]
    path = checked(Path(source["path"]), source["sha256"])
    raw, colors, wb, matrix = observation(scene, path)
    raw = np.asarray(raw)
    reference = CACHE / "references" / sha(REGISTRY)
    ref_hashes = json.loads((reference / "hashes.json").read_text())
    results = {
        "source": source,
        "registry_sha256": sha(REGISTRY),
        "program_sha256": sha(Path(__file__)),
        "cases": {},
    }
    runs = {}
    quality = CACHE / "runs/plaque-v1-quality"
    quality_receipt = json.loads((quality / "receipt.json").read_text())
    results["quality_sha256"] = quality_receipt["checkpoint_sha256"]
    for name, ck in args.run:
        base = CACHE / "runs" / name
        receipt = json.loads((base / "receipt.json").read_text())
        model, state, policy = load_unified(Path(ck), receipt["checkpoint_sha256"])
        if receipt["registry_sha256"] != sha(REGISTRY) or policy != receipt["policy"]:
            raise ValueError("Different raw grid or rendering")
        runs[name] = (base, receipt, model, f"{model.family} {state['step']:,}")

    rows = []
    keys = {f"cab/{profile}/{region}" for profile in scene["profiles"] for region in scene["regions"]}
    for key in sorted(keys):
        _, profile, region = key.split("/")
        case = next(iter(runs.values()))[1]["cases"][key]
        x, y, w, h = case["sensor_xywh"]
        noise = case["noise"]
        # The detection rule sees only the mosaic. The 8-pixel margin supports the same-phase median.
        pad = 8
        sl = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
        tile = raw[sl]
        median = np.empty_like(tile)
        for dy in range(2):
            for dx in range(2):
                median[dy::2, dx::2] = median_filter(tile[dy::2, dx::2], 5)
        center = np.s_[pad : pad + h, pad : pad + w]
        local = median[center]
        measured = tile[center]
        affected = (measured < 0) & (
            measured < local - 4 * np.sqrt(noise["shot"] * local.clip(0) + noise["read"])
        )
        edited = raw.copy()
        np.copyto(edited[y : y + h, x : x + w], local, where=affected)
        row = {
            "sensor_xywh": [x, y, w, h],
            "display_ev": case["display_ev"],
            "noise": noise,
            "changed_input_sites": int(affected.sum()),
            "models": {},
        }
        results["cases"][key] = row
        with ExitStack() as stack:

            def ref(filename, region=region):
                rel = f"cab/{region}/{filename}.png"
                return stack.enter_context(
                    Image.open(checked(reference / rel, ref_hashes[rel]))
                ).convert("RGB")

            q = stack.enter_context(
                Image.open(
                    checked(
                        quality / key / "restored.png", quality_receipt["cases"][key]["png_sha256"]
                    )
                )
            ).convert("RGB")
            panels = [("Noisy CFA", ref("noisy")), ("Quality", q)]
            row["quality_specks"] = len(specks(q))
            for label_name, (base, receipt, net, title) in runs.items():
                saved = receipt["cases"][key]
                if any(saved[k] != case[k] for k in ("sensor_xywh", "display_ev", "noise")):
                    raise ValueError("Mismatched native case")
                optics = saved["joint_ca"]
                field, binding = camera_prior(path, raw.shape, optics["prior"])
                if json.loads(json.dumps(binding["profile"])) != optics["profile"]:
                    raise ValueError("Calibration mismatch")
                net.saturation_cutoff = optics["saturation_cutoffs_per_phase"]
                net.optical_sigma = optics["blur"]["sigma_rgb_px"]
                options = dict(
                    **receipt["policy"],
                    wb=wb,
                    matrix=matrix,
                    roi=(x, y, w, h),
                    lens_profile=field,
                    **noise,
                )
                original = restore_tiled(net, raw, colors, **options)[0].cpu()
                frozen = np.load(checked(base / key / "linear.npy", saved["sensor_chw_sha256"]))
                if not np.array_equal(original.numpy(), frozen):
                    raise ValueError(f"Original pixels failed exact replay: {label_name}, {key}")
                after = restore_tiled(net, edited, colors, **options)[0].cpu()
                before_rgb = display(original, wb, matrix, case["display_ev"])
                after_rgb = display(after, wb, matrix, case["display_ev"])
                before, post = specks(before_rgb), specks(after_rgb)
                row["models"][label_name] = {
                    "checkpoint_sha256": receipt["checkpoint_sha256"],
                    "original_linear_sha256": saved["sensor_chw_sha256"],
                    "original_specks": len(before),
                    "edited_specks": len(post),
                    "original_centers_at_changed_sites": sum(
                        bool(affected[v, u]) for v, u in before
                    ),
                    "original_centers_sensor_xy": [[u + x, v + y] for v, u in before],
                }
                panels.extend([(title, before_rgb), (title + " · input test", after_rgb)])
            panels.append(("ISO 100 AHD reference", ref("iso100-ahd")))
            rows.append((f"DSCF3842 · {region} · {profile} · +4 EV", panels))
    out = args.output / "cab-specks.png"
    board(out, rows)
    results["board_sha256"] = sha(out)
    results["definition"] = (
        "One darkest pixel per 8-connected component with display green >35 codes below its 5x5 median. Diagnostic input changes only negative samples in each ROI more than four modeled standard deviations below their same-CFA-phase 5x5 median."
    )
    (args.output / "cab-specks.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
