"""Source-bound direct CA evaluations on canonical inputs and held-out optical scenes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from evaluate_ca_corpus import Window
from evaluate_packed_research import primary
from fixed_qualitative import bayer_crop, display, sha
from prepare_ca_scenes import synthetic_canvas
from report_fixed_qualitative import board
from scipy.ndimage import map_coordinates

from demosaic.ca_data import CACorpus
from demosaic.ca_direct import load_direct
from demosaic.ca_edges import geometric
from demosaic.ca_optics import observe
from demosaic.cfa import color_indices, pack, unpack
from demosaic.inference import restore_tiled
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode


class CanonicalAdapter:
    def __init__(self, model):
        self.model = model

    def set_noise(self, shot, read):
        self.shot, self.read = shot, read

    def __call__(self, packed, variance, colors, wb, matrix):
        raw = unpack(packed)[:, 0]
        n, h, w = raw.shape
        return self.model(
            raw,
            raw.new_zeros(n, 4, h, w),
            colors,
            wb,
            raw.new_full((n,), self.shot),
            raw.new_full((n,), self.read),
        )


def quality(raw, colors, wb, matrix, shot, read, parent, policy):
    return restore_tiled(parent, raw, colors, shot=shot, read=read, wb=wb, matrix=matrix, **policy)[
        0
    ]


def warp_rgb(image, red_grid, blue_grid):
    planes = image.numpy()
    return torch.from_numpy(
        np.stack(
            (
                map_coordinates(planes[0], red_grid, order=3, mode="nearest"),
                planes[1],
                map_coordinates(planes[2], blue_grid, order=3, mode="nearest"),
            )
        )
    )


def measure(image, truth):
    err = image - truth
    mse = err.square().mean().clamp_min(1e-20)
    # Error relative to known scene derivatives penalizes both softening and false texture.
    grad = (err.diff(dim=-1).abs().mean() + err.diff(dim=-2).abs().mean()) * 0.5
    return {
        "linear_psnr_db": float(-10 * torch.log10(mse)),
        "gradient_mae_dn16": float(65535 * grad),
    }


def ca_panel(model, binding, out, *, spectral=False, unified=False):
    label = "Unified GAT" if unified else "Spectral CA" if spectral else "Direct CA"

    def predict(raw, field, colors, wb, shot, read, matrix):
        if not (spectral or unified):
            return model(raw, field, colors, wb, shot, read)
        model.set_noise(shot, read)
        packed = pack(raw[:, None])
        var = packed.clamp_min(0) * shot[:, None, None, None] + read[:, None, None, None]
        camera = torch.as_tensor(matrix, device=raw.device, dtype=raw.dtype).reshape(-1, 3, 3)
        return model(packed, var, colors, wb, camera, lens_offsets=field)

    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    assert sha(Path(cfg["manifest"])) == cfg["manifest_sha256"]
    parent, _, policy = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
    corpus = CACorpus(cfg["manifest"], split="val", size=128, seed=814063)
    selected = np.random.default_rng(65137).choice(len(corpus), 32, replace=False)
    rows = []
    for i in selected:
        item = corpus[int(i)]
        cam = item["camera"]
        w = Window(item)
        raw = item["raw"]
        wb = cam["wb"]
        matrix = torch.tensor(cam["camera_inverse"]).inverse().tolist()
        colors = color_indices(cam["pattern"])
        q = quality(raw.numpy(), colors, wb, matrix, cam["shot"], cam["read"], parent, policy)
        roi = (16, 16, 96, 96)
        n = raw.shape[-1]
        yy, xx = np.mgrid[:n, :n]
        offsets = np.stack([z for c in (0, 2) for z in w.offset(xx, yy, raw.shape, c)])
        m = torch.from_numpy(offsets).float().cuda()[None]
        args = (
            colors.cuda()[None],
            torch.tensor(wb, device="cuda")[None],
            torch.tensor([cam["shot"]], device="cuda"),
            torch.tensor([cam["read"]], device="cuda"),
        )
        predictions = {
            "Quality": q[:, 16:-16, 16:-16],
            "Q + geometric": torch.from_numpy(geometric(q.numpy(), (0, 0), roi, raw.shape, w)),
        }
        for name, field in ((label, m), ("Zero field", m * 0), ("Reversed field", -m)):
            image = predict(raw.cuda()[None], field, *args, matrix)[0].cpu()
            predictions[name] = image[:, 16:-16, 16:-16]
            if name == "Zero field":
                predictions["Direct then geometric"] = torch.from_numpy(
                    geometric(image.numpy(), (0, 0), roi, raw.shape, w)
                )
        if unified:
            predictions["Blind optics"] = predict(raw.cuda()[None], None, *args, matrix)[0].cpu()[:, 16:-16, 16:-16]
        gt = item["target"][:, 16:-16, 16:-16]
        row = {k: v for k, v in item.items() if k not in ("raw", "target")}
        row["metrics"] = {k: measure(im, gt) for k, im in predictions.items()}
        rows.append(row)
        if len(rows) <= 2:
            panels = [
                ("Noisy CFA", bayer_crop(raw.numpy(), roi, wb, cam["pattern"])),
                ("Q + geometric", predictions["Q + geometric"]),
                (label, predictions[label]),
                ("Exact target", gt),
            ]
            board(
                out / f"target-{len(rows)}.png",
                [
                    (
                        f"CA validation   0 EV   {cam['pattern']}",
                        [(name, display(im, wb, matrix, 0)) for name, im in panels],
                    )
                ],
            )
    # Fresh held-out photos and independent procedural seeds under the same physical
    # sensor model as training, sampled from the validation split before inference.
    lookup = {
        r["id"]: r
        for r in map(json.loads, Path(cfg["manifest"]).read_text().splitlines())
        if r["split"] == "val"
    }
    rng = np.random.default_rng(914357)
    fresh = rng.choice(sorted(set(lookup) - {r["source_id"] for r in rows}), 128, replace=False)
    fresh_rows = []
    for index in range(len(fresh) + 48):
        seed = 988533 + index
        if index < len(fresh):
            ident = str(fresh[index])
            im = np.load(Path(cfg["manifest"]).parent / lookup[ident]["cache"], mmap_mode="r")
            side = min(244, min(im.shape[:2]))
            size = min(96, ((side - 44) // 2) // 8 * 8)
            y, x = [int(rng.integers(v - side + 1)) for v in im.shape[:2]]
            canvas = np.array(im[y : y + side, x : x + side], copy=True)
            source_roi = [x, y, side, side]
            kind = "photo"
        else:
            size, side = 96, 244
            ident = f"optical-procedural-holdout-{seed}"
            canvas = synthetic_canvas(side, seed)
            source_roi = [0, 0, side, side]
            kind = "procedural"
        metadata = {}
        raw, field, colors, wb, shot, read, gt = observe(
            torch.from_numpy(canvas).cuda()[None],
            torch.Generator(device="cuda").manual_seed(seed),
            size,
            metadata=metadata,
        )
        matrix = torch.linalg.inv(metadata["camera_inverse"])
        pred = predict(raw, field, colors, wb, shot, read, matrix)[0].cpu()
        zero = predict(raw, field * 0, colors, wb, shot, read, matrix)[0].cpu()
        q = quality(
            raw[0].cpu().numpy(),
            colors[0].cpu(),
            wb[0].tolist(),
            torch.linalg.inv(metadata["camera_inverse"][0]).cpu().tolist(),
            shot.item(),
            read.item(),
            parent,
            policy,
        )
        red_dx, red_dy, blue_dx, blue_dy = field[0].cpu().numpy()
        yy, xx = np.mgrid[:size, :size]
        red_grid = (yy + red_dy, xx + red_dx)
        blue_grid = (yy + blue_dy, xx + blue_dx)
        cut = np.s_[:, 12:-12, 12:-12]
        truth = gt[0].cpu()[cut]
        estimates = {
            "Quality": q,
            "Q + geometric": warp_rgb(q, red_grid, blue_grid),
            "Direct then geometric": warp_rgb(zero, red_grid, blue_grid),
            label: pred,
            "Zero field": zero,
        }
        if unified:
            estimates["Blind optics"] = predict(raw, None, colors, wb, shot, read, matrix)[0].cpu()
        sharp_scores = {}
        if spectral or unified:
            sharp_raw, *_, sharp = observe(
                torch.from_numpy(canvas).cuda()[None],
                torch.Generator(device="cuda").manual_seed(seed),
                size,
                target_sigma_subtract=0.45,
            )
            if not torch.equal(sharp_raw, raw):
                raise ValueError("Changing the target changed the sensor observation")
            if unified and hasattr(model, "optical_head"):
                # Keep the blind-width comparison unchanged. Supply the simulated
                # relative PSF only for the separate sharper-target measurement.
                widths = (metadata["sensor_sigma"].square() -
                          (metadata["target_sigma"] - 0.45).clamp_min(0).square()).clamp_min(0).sqrt()
                packed = pack(raw[:, None])
                calibrated = model(packed, None, colors, wb, matrix, lens_offsets=field, blur_sigma=widths)
                sharp_scores["calibrated_width_rgb"] = widths[0].cpu().tolist()
                sharp_scores["calibrated_sharp_metrics"] = measure(calibrated[0].cpu()[cut], sharp[0].cpu()[cut])
            sharp_scores["sharp_target_metrics"] = {
                k: measure(a[cut], sharp[0].cpu()[cut]) for k, a in estimates.items()
            }
        fresh_rows.append(
            {
                "kind": kind,
                "source_id": ident,
                "source_xywh": source_roi,
                "seed": seed,
                "size": size,
                "crop_border": 12,
                "colors": colors[0].tolist(),
                "wb": wb[0].tolist(),
                "shot": shot.item(),
                "read": read.item(),
                "max_offset": float(field.abs().max()),
                "optics": {k: v[0].cpu().tolist() for k, v in metadata.items()},
                "metrics": {k: measure(a[cut], truth) for k, a in estimates.items()},
                **sharp_scores,
            }
        )

    def means(rr, key="metrics"):
        return {
            name: {metric: float(np.mean([r[key][name][metric] for r in rr])) for metric in mm}
            for name, mm in rr[0][key].items()
        }

    initialization = (
        "DRUNet teacher transfer and fitted sensor and RGB projections" if unified
        else "Quality backbone and new measurement path" if spectral else "random"
    )
    if binding.get("architecture") == "NativeSensorBackbone":
        initialization = f"Native {binding['backbone']} with independent RGB donor weights"
    if "parent_ema_sha256" in binding:
        initialization = f"Native {binding['backbone']} continued from EMA {binding['parent_ema_sha256']}"
    report = {
        "checkpoint": binding,
        "initialization": initialization,
        "quality_control_sha256": MODES["quality"].sha256,
        "manifest_sha256": cfg["manifest_sha256"],
        "matched32": means(rows),
        "fresh128": means([r for r in fresh_rows if r["kind"] == "photo"]),
        "procedural48": means([r for r in fresh_rows if r["kind"] == "procedural"]),
        "rows": rows,
        "fresh_rows": fresh_rows,
    }
    if spectral or unified:
        report["sharp_target_sigma_subtract"] = 0.45
        report["sharp_fresh128"] = means(
            [r for r in fresh_rows if r["kind"] == "photo"], "sharp_target_metrics"
        )
        report["sharp_procedural48"] = means(
            [r for r in fresh_rows if r["kind"] == "procedural"], "sharp_target_metrics"
        )
    if "calibrated_sharp_metrics" in fresh_rows[0]:
        for name, kind in (("fresh128", "photo"), ("procedural48", "procedural")):
            report["calibrated_sharp_" + name] = {
                k: float(np.mean([r["calibrated_sharp_metrics"][k] for r in fresh_rows if r["kind"]==kind]))
                for k in fresh_rows[0]["calibrated_sharp_metrics"]
            }
    (out / "optical.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if unified:
        write_triplet_provenance(out, report)
    print({k: report[k] for k in ("matched32", "fresh128", "procedural48")}, flush=True)


def write_triplet_provenance(out, report):
    rows = []
    for index, case in enumerate(report["rows"][:2], 1):
        name = f"target-{index}.png"
        x, y = case["origin_xy"]
        camera = case["camera"]
        rows.append(
            {
                "image": name,
                "sha256": sha(out / name),
                "source_id": case["source_id"],
                "source_xywh": case["source_xywh"],
                "detector_xywh": [x + 16, y + 16, 96, 96],
                "model_input_xywh": [16, 16, 96, 96],
                "noise": {k: camera[k] for k in ("shot", "read")},
                "display_ev": 0,
                "pattern": camera["pattern"],
                "checkpoint_sha256": report["checkpoint"]["sha256"],
            }
        )
    record = {
        "optical_sha256": sha(out / "optical.json"),
        "reference": "Exact integrated RGB from a held-out QI photograph and simulated sensor. "
        "All native columns share white balance, color matrix and sRGB transfer. "
        "The noisy column uses Malvar interpolation.",
        "rows": rows,
    }
    (out / "triplets.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["primary", "optical"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--spectral", action="store_true")
    group.add_argument("--unified", action="store_true")
    parser.add_argument(
        "--primary-cache", type=Path, help="Resume hash-bound per-batch fixed-panel measurements"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    weight_kind = "EMA"
    if args.unified:
        from safetensors import safe_open
        from demosaic.unified_inference import load_unified

        digest = sha(args.checkpoint)
        model, state, _ = load_unified(args.checkpoint, digest)
        if state["step"] != args.step:
            parser.error("Requested step differs from the unified checkpoint")
        with safe_open(args.checkpoint, framework="pt") as f:
            metadata = f.metadata()
            weight_kind = metadata["weights"]
    elif args.spectral:
        from demosaic.spectral_ca import build_spectral

        model, _ = build_spectral(args.checkpoint)
        digest = sha(args.checkpoint)
    else:
        model, digest = load_direct(args.checkpoint, "cuda")
    binding = {"sha256": digest, "step": args.step, "weights": weight_kind}
    if args.unified and metadata["architecture"] == "NativeSensorBackbone":
        binding.update(
            architecture=metadata["architecture"],
            backbone=metadata["backbone"],
            donor_sha256=metadata["donor"],
            recipe_sha256=metadata.get("recipe"),
        )
    if args.unified and "parent_ema_sha256" in metadata:
        binding["parent_ema_sha256"] = metadata["parent_ema_sha256"]
    with torch.inference_mode(), ieee_fp32():
        if args.panel == "primary":
            start = time.monotonic()
            cache = None
            if args.primary_cache:
                import hashlib

                from evaluate_packed_research import INDEX_SHA

                import demosaic

                package = Path(demosaic.__file__).parent
                sources = [
                    Path(__file__),
                    Path(__file__).with_name("evaluate_packed_research.py"),
                    Path(__file__).with_name("collect_scene_primary_compact.py"),
                    *(
                        package / name
                        for name in (
                            "spectral_ca.py",
                            "ca_direct.py",
                            "model.py",
                            "pretrained_rgb.py",
                            "vst.py",
                            "cfa.py",
                            "precision.py",
                        )
                    ),
                ]
                if args.unified:
                    sources += [package / n for n in ("unified_gat.py", "bayer_geometry.py", "pretrained_rgb.py", "cfa.py", "unified_inference.py")]
                if getattr(model, "sensor_frame_geometry", False):
                    sources.extend([package / "unified_frame.py", package / "frame_geometry.py"])
                    if getattr(model, "spectrum", None) is not None:
                        sources.append(package / "green_spectrum.py")
                architecture = type(model).__name__
                if architecture in ("SensorNAF", "PackedSensorNAF"):
                    sources.extend(package / n for n in ("unified_naf.py", "native_spectrum.py", "sensor_optics.py"))
                if getattr(model, "detector_prox", None) is not None:
                    sources.append(package / "detector_prox.py")
                if architecture == "PackedSensorNAF":
                    sources.append(package / "unified_packed_naf.py")
                if args.unified and "native_optical_readout" in metadata:
                    sources.append(package / "native_optical.py")
                if architecture in ("DetailNAFNet", "DirectionalNAFNet"):
                    sources.extend(package / n for n in ("native_detail.py", "read_likelihood.py"))
                if architecture == "DirectionalNAFNet":
                    sources.extend(package / n for n in ("directional_nafnet.py", "sensor_optics.py"))
                if architecture in ("NativeSensorBackbone", "OpticalNAFNet", "DetailNAFNet", "DirectionalNAFNet"):
                    sources.extend(package / n for n in (
                        "unified_backbone.py", "backbones/restormer.py", "backbones/native_nafnet.py", "backbones/native_nafx.py",
                        "unified_radiometry.py", "unified_frame.py", "noiseless_optics.py",
                    ))
                    if getattr(model, "custom_native_trunk", False):
                        sources.append(package / "backbones/native_warm.py")
                if architecture == "CameraStemGAT":
                    sources.append(package / "unified_radiometry.py")
                    sources.extend(package / n for n in ("unified_camera_stem.py", "native_spectrum.py"))
                if architecture == "NativeFrameGAT":
                    sources.extend(package / n for n in ("unified_native_frame.py", "native_spectrum.py"))
                if getattr(model, "noise_anchor", None) is not None:
                    sources.append(package / "noise_anchor.py")
                if args.spectral and model.measurements.support is not None:
                    sources.append(package / "spectral_support.py")
                if args.spectral and model.direct_inverse is not None:
                    sources.append(package / "ca_network.py")
                if args.spectral and getattr(model, "optical_readout", None) is not None:
                    sources.append(package / "sensor_optics.py")
                identity = [
                    digest,
                    INDEX_SHA,
                    torch.__version__,
                    torch.cuda.get_device_name(),
                    "CUDA IEEE FP32",
                    *(sha(p) for p in sources),
                ]
                cache = (
                    args.primary_cache / hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                )
            report = primary(
                model if args.spectral or args.unified else CanonicalAdapter(model),
                args.output,
                cache=cache,
            )
            report.update(
                checkpoint=binding, precision="CUDA IEEE FP32", seconds=time.monotonic() - start
            )
            (args.output / "primary.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["means"], flush=True)
        else:
            ca_panel(model, binding, args.output, spectral=args.spectral, unified=args.unified)


if __name__ == "__main__":
    main()
