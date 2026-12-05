"""Measure the internal lens estimates and reconstruction on matched held-out sensor observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fixed_qualitative import sha
from demosaic.ca_optics import displacement, observe
from demosaic.cfa import pack
from demosaic.unified_inference import load_unified


def true_field(meta, size):
    center = meta["sensor_hw"].flip(1).float() / 2
    delta = (meta["origin_xy"] - center)[:, :, None, None]
    axis = torch.arange(size, device=center.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    dx, dy = displacement(
        x + delta[:, :1],
        y + delta[:, 1:],
        center.norm(dim=1)[:, None, None, None],
        meta["coefficients"],
    )
    return torch.stack((dx[:, 0], dy[:, 0], dx[:, 1], dy[:, 1]), 1)


def epe(field, truth):
    b, _, h, w = field.shape
    return (
        (field - truth)
        .reshape(b, 2, 2, h, w)
        .norm(dim=2)[..., 12:-12, 12:-12]
        .mean((0, 2, 3))
        .tolist()
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    config = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(config["manifest"])
    assert sha(manifest) == config["manifest_sha256"]
    entries = [r for r in map(json.loads, manifest.read_text().splitlines()) if r["split"] == "val"]
    model, binding, _ = load_unified(args.checkpoint, sha(args.checkpoint))
    rng = np.random.default_rng(280714)
    rows = []
    for i, ix in enumerate(rng.choice(len(entries), args.count, replace=False)):
        row = entries[ix]
        image = np.load(manifest.parent / row["cache"], mmap_mode="r")
        side = min(244, *image.shape[:2])
        size = min(96, ((side - 44) // 2) // 8 * 8)
        y, x = [int(rng.integers(v - side + 1)) for v in image.shape[:2]]
        canvas = torch.from_numpy(image[y : y + side, x : x + side].copy()).cuda()[None]
        meta = {}
        seed = 971204 + i
        raw, prior, colors, wb, shot, read, gt = observe(
            canvas,
            torch.Generator(device="cuda").manual_seed(seed),
            size,
            metadata=meta,
            target_headroom=True,
            target_sigma_subtract=0.45,
            exposure_stops=(-2, 4),
            complex_lens=bool(i % 2),
        )
        model.set_noise(shot, read)
        physical = {}
        if getattr(model, "sensor_frame_geometry", False):
            from demosaic.frame_geometry import sensor_frame

            physical["sensor_frame"] = sensor_frame(
                meta["origin_xy"], meta["sensor_hw"], device=raw.device
            )
            physical["matrix"] = meta["camera_inverse"].inverse()
            physical["saturation_cutoff"] = (
                1 - 0.5 / (meta["adc_levels"] * (1 - meta["black"]))
            ).reshape(-1, 1, 1, 1)
        truth = true_field(meta, size)
        sigma = meta["sensor_sigma"]
        clip = raw[:, 12:-12, 12:-12] >= 1 - 1e-6
        sites = colors.reshape(1, 2, 2).repeat(1, size // 2, size // 2)[:, 12:-12, 12:-12]
        record = dict(
            source_id=row["id"],
            source_xywh=[x, y, side, side],
            seed=seed,
            complex_psf=bool(i % 2),
            shot=float(shot),
            read=float(read),
            sigma=sigma[0].tolist(),
            prior_epe=epe(prior, truth),
            zero_epe=epe(prior * 0, truth),
            clipped_sites=int(clip.sum()),
            modes={},
        )
        for label, ca, blur in (
            ("blind", None, None),
            ("CA prior", prior, None),
            ("CA and blur priors", prior, sigma),
            ("reversed CA prior", -prior, sigma),
        ):
            with torch.autocast("cuda", dtype=torch.float16):
                pred, aux = model(
                    pack(raw[:, None]),
                    None,
                    colors,
                    wb,
                    lens_offsets=ca,
                    blur_sigma=blur,
                    return_aux=True,
                    **physical,
                )
            err = (pred - gt)[..., 12:-12, 12:-12]
            clipped_err = err.gather(1, sites[:, None]).squeeze(1)[clip]
            record["modes"][label] = dict(
                linear_psnr=float(-10 * err.square().mean().clamp_min(1e-20).log10()),
                epe=epe(aux["field"], truth),
                estimated_sigma=aux["blur"][..., 12:-12, 12:-12].mean((0, 2, 3)).tolist(),
                sigma_mae=float(
                    (aux["blur"][..., 12:-12, 12:-12] - sigma[:, :, None, None]).abs().mean()
                ),
                clipped_squared_error=float(clipped_err.square().sum()),
                clipped_signed_error=float(clipped_err.sum()),
            )
        rows.append(record)
    summary = {}
    for label in rows[0]["modes"]:
        modes = [r["modes"][label] for r in rows]
        n = sum(r["clipped_sites"] for r in rows)
        summary[label] = dict(
            linear_psnr=float(np.mean([m["linear_psnr"] for m in modes])),
            red_blue_epe=np.mean([m["epe"] for m in modes], axis=0).tolist(),
            sigma_mae=float(np.mean([m["sigma_mae"] for m in modes])),
            clipped_sites=n,
            clipped_target_rmse=float(np.sqrt(sum(m["clipped_squared_error"] for m in modes) / n))
            if n
            else None,
        )
    args.output.write_text(
        json.dumps(
            dict(
                checkpoint=binding,
                code_sha256=sha(Path(__file__)),
                manifest_sha256=sha(manifest),
                supplied_red_blue_epe=np.mean([r["prior_epe"] for r in rows], axis=0).tolist(),
                blind_zero_red_blue_epe=np.mean([r["zero_epe"] for r in rows], axis=0).tolist(),
                summary=summary,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
