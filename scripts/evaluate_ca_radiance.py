"""Compare clipped and headroom-preserving optical targets on the same frozen observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_direct_ca import measure, quality, warp_rgb
from fixed_qualitative import sha
from prepare_ca_scenes import synthetic_canvas

from demosaic.ca_direct import load_direct
from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.color import render
from demosaic.precision import ieee_fp32
from demosaic.release_models import MODES, checkpoint_path
from demosaic.restore import load_mode
from demosaic.bayer_geometry import rectified_phases
from research_restore import load_candidate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optical_receipt", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument(
        "--frequency-output",
        type=Path,
        help="Measure transfer and error against sharp green targets by frequency band",
    )
    args = p.parse_args()
    endpoints = {f.stem: load_candidate(f)[0] for f in args.checkpoints}
    direct, direct_sha = load_direct(checkpoint_path("direct-ca"), "cuda")
    identities = {f.stem: sha(f) for f in args.checkpoints}
    identities.update({"Q + geometric": MODES["quality"].sha256, "Direct CA": direct_sha})
    if args.frequency_output:
        identities["Quality on rectified CFA"] = MODES["quality"].sha256
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    if sha(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Changed optical corpus")
    photos = {
        r["id"]: r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "val"
    }
    cases = json.loads(args.optical_receipt.read_text())["fresh_rows"]
    rows = []
    frequency_rows = []
    with torch.inference_mode(), ieee_fp32():
        # The historical optical protocol loads the public Quality policy here.
        # It selects high float32 matmul precision before simulating the camera.
        base, _, policy = load_mode("quality", checkpoint_path("quality"), MODES["quality"].sha256)
        precision = {
            "matmul": torch.backends.cuda.matmul.fp32_precision,
            "convolution": torch.backends.cudnn.conv.fp32_precision,
            "quality_inference": policy["precision"],
        }
        for case in cases:
            size, seed, ident = case["size"], case["seed"], case["source_id"]
            x, y, w, h = case["source_xywh"]
            if case["kind"] == "photo":
                source = manifest.parent / photos[ident]["cache"]
                if sha(source) != photos[ident]["cache_sha256"]:
                    raise ValueError(f"Changed optical source {ident}")
                canvas = np.array(np.load(source, mmap_mode="r")[y : y + h, x : x + w], copy=True)
            else:
                canvas = synthetic_canvas(w, seed)
            canvas = torch.from_numpy(canvas).cuda()[None]
            metadata = {}

            clipped, physical = [
                observe(
                    canvas,
                    torch.Generator(device="cuda").manual_seed(seed),
                    size,
                    metadata=metadata,
                    target_sigma_subtract=0.45,
                    target_headroom=headroom,
                )
                for headroom in (False, True)
            ]
            raw, field, colors, wb, shot, read, truth = physical
            if not torch.equal(clipped[0], raw) or not torch.equal(clipped[-1], truth.clamp(0, 1)):
                raise ValueError("Headroom changed the observation or in-range target")
            matrix = metadata["camera_inverse"].inverse()
            q = quality(
                raw[0].cpu().numpy(),
                colors[0].cpu(),
                wb[0].tolist(),
                torch.linalg.inv(metadata["camera_inverse"][0]).cpu().tolist(),
                shot.item(),
                read.item(),
                base,
                policy,
            )
            yy, xx = np.indices((size, size))
            rx, ry, bx, by = field[0].cpu().numpy()
            predictions = {
                "Q + geometric": warp_rgb(q, (yy + ry, xx + rx), (yy + by, xx + bx)).cuda()[None],
                "Direct CA": direct(raw, field, colors, wb, shot, read),
            }
            packed = pack(raw[:, None])
            variance = packed.clamp_min(0) * shot[:, None, None, None] + read[:, None, None, None]
            if args.frequency_output:
                base.set_noise(shot, read)
                aligned = rectified_phases(packed, colors, field)
                predictions["Quality on rectified CFA"] = base(
                    aligned, variance, colors, wb, matrix
                )
            for label, model in endpoints.items():
                model.set_noise(shot, read)
                predictions[label] = model(packed, variance, colors, wb, matrix, lens_offsets=field)
            border = case["crop_border"]
            cut = np.s_[0, :, border:-border, border:-border]
            gt = truth[cut]
            bounded = clipped[-1][cut]
            in_range = gt.amax(dim=0) < 0.98
            display = render(truth, wb, matrix)[cut]
            result = {}
            for label, v in predictions.items():
                metrics = measure(v[cut], gt)
                metrics["clipped_target_psnr_db"] = measure(v[cut], bounded)["linear_psnr_db"]
                metrics["rendered_psnr_db"] = measure(render(v, wb, matrix)[cut], display)[
                    "linear_psnr_db"
                ]
                if in_range.any():
                    err = (v[cut] - gt)[:, in_range]
                    metrics["in_range_linear_psnr_db"] = float(
                        -10 * err.square().mean().clamp_min(1e-20).log10()
                    )
                result[label] = metrics
            if args.frequency_output:
                from score_ca_transfer import frequency_bands

                # All methods use the same green plane, central pixels and taper.
                spans = frequency_bands(
                    gt[1].cpu().numpy(),
                    {name: value[cut][1].cpu().numpy() for name, value in predictions.items()},
                )
                frequency_rows.append(
                    {"id": ident, "seed": seed, "kind": case["kind"], "bands": spans}
                )
            baseline = case["sharp_target_metrics"]["Q + geometric"]["linear_psnr_db"]
            if abs(result["Q + geometric"]["clipped_target_psnr_db"] - baseline) > 0.002:
                raise ValueError(
                    f"Historical geometric control differs on {ident}: {baseline} vs {result['Q + geometric']['clipped_target_psnr_db']}"
                )
            rows.append(
                {
                    "id": ident,
                    "seed": seed,
                    "kind": case["kind"],
                    "target_above_white_fraction": float((gt > 1).float().mean()),
                    "metrics": result,
                }
            )
    means = {}
    for kind in ("photo", "procedural"):
        subset = [r["metrics"] for r in rows if r["kind"] == kind]
        means[kind] = {
            name: {
                metric: float(np.mean([r[name][metric] for r in subset if metric in r[name]]))
                for metric in (
                    "linear_psnr_db",
                    "gradient_mae_dn16",
                    "clipped_target_psnr_db",
                    "rendered_psnr_db",
                    "in_range_linear_psnr_db",
                )
            }
            for name in identities
        }
    out = {
        "precision": precision,
        "optical_sha256": sha(args.optical_receipt),
        "code_sha256": sha(Path(__file__)),
        "checkpoints": identities,
        "means": means,
        "rows": rows,
    }
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if args.frequency_output:
        import score_ca_transfer

        score_ca_transfer.write_report(
            args.frequency_output, frequency_rows, args.output, identities
        )
    print(means, flush=True)


if __name__ == "__main__":
    main()
