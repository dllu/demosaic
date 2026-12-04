"""Calibrate the spectral transfer and pretrained readout against independent optical training scenes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from prepare_ca_scenes import digest
from safetensors.torch import load_file, save_file
from train_spectral_ca import PROFILES, textured_scenes

from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.release_models import MODES, checkpoint_path
from demosaic.spectral_ca import build_spectral


def calibrate_readout(args):
    start = time.monotonic()
    model, _ = build_spectral(args.weights)
    model.eval()
    original = load_file(checkpoint_path("quality"))["pretrained_rgb.network.m_tail.weight"].to(
        "cuda"
    )
    tail = model.backbone.pretrained_rgb.network.m_tail.weight
    learned = tail.detach().clone()
    bank = json.loads((args.bank / "bank.json").read_text())
    rng = np.random.default_rng(604221)
    shards = rng.choice(bank["shards"], 96, replace=False)
    candidates = [0.0, 0.25, 0.5, 1.0]
    records = []
    for i, shard in enumerate(shards):
        path = args.bank / shard["file"]
        if digest(path) != shard["sha256"]:
            raise ValueError("Calibration bank hash mismatch")
        ar = np.load(path, mmap_mode="r")
        ix = rng.choice(len(ar), 12, replace=False)
        scene = torch.from_numpy(np.array(ar[ix], copy=True)).cuda().to(torch.int32)
        gen = torch.Generator(device="cuda").manual_seed(170922 + i)
        n = 64
        kind = "ideal" if i % 4 < 2 else "optical"
        if i % 4 == 3:
            kind = "wires"
            n = 192
            scene = textured_scenes(scene[:6], gen, n)
        noise = PROFILES[5 + i // 4 % 3] if kind == "wires" else PROFILES[i // 4 % 8]
        md = {}
        raw, mp, c, wb, _, _, gt = observe(
            scene,
            gen,
            n,
            metadata=md,
            noise_profile=noise,
            target_sigma_subtract=0.45,
            ideal_lens=kind == "ideal",
        )
        a = pack(raw[:, None])
        model.set_noise(*noise)
        with torch.inference_mode():
            residual, signal = model.measurements(
                a,
                c,
                None if kind == "ideal" else mp,
                a.new_tensor(noise[0]).view(1, 1, 1, 1),
                a.new_tensor(noise[1]).view(1, 1, 1, 1),
            )
            var = a.clamp_min(0) * noise[0] + noise[1]
            mat = md["camera_inverse"].inverse()
            for alpha in candidates:
                tail.copy_(torch.lerp(original, learned, alpha))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.backbone(residual, var, c, wb, mat)
                # Exposure-normalized radiance error. Record exact quadratic loss
                # sufficient statistics for every source so coefficients are auditable.
                cut = (slice(None), slice(None), slice(10, -10), slice(10, -10))
                scale = gt[cut].mean((1, 2, 3), keepdim=True) + 0.003
                diff = (gt - pred)[cut] / scale
                sig = signal[cut] / scale
                stats = (
                    torch.stack(
                        [v.mean((1, 2, 3)) for v in (diff.square(), diff * sig, sig.square())], 1
                    )
                    .cpu()
                    .tolist()
                )
                for j, terms in enumerate(stats):
                    records.append(
                        {"kind": kind, "seed": i, "example": j, "alpha": alpha, "terms": terms}
                    )

    # Equal contributions from sharp natural photos, blurred natural photos and
    # periodic/flat controls, regardless of how many fit in the device batch.
    def totals(alpha):
        groups = []
        for kind in ("ideal", "optical", "wires"):
            groups.append(
                np.mean(
                    [r["terms"] for r in records if r["alpha"] == alpha and r["kind"] == kind], 0
                )
            )
        ss, sp, pp = np.mean(groups, 0)
        gain = float(np.clip(sp / max(pp, 1.0e-12), 0, 3))
        return {
            "alpha": alpha,
            "gain": gain,
            "loss": float(ss - 2 * gain * sp + gain**2 * pp),
            "groups": np.array(groups).tolist(),
        }

    scores = [totals(x) for x in candidates]
    best = min(scores, key=lambda r: r["loss"])
    data = load_file(args.weights)
    data["tail.weight"] = torch.lerp(original.cpu(), learned.cpu(), best["alpha"]).contiguous()
    data["transfer_gain"] = torch.tensor(best["gain"])
    out = args.output / "spectral-ca-calibrated.safetensors"
    save_file(
        data,
        out,
        metadata={"step": "7781", "parent": MODES["quality"].sha256, "weights": "calibrated EMA"},
    )
    report = {
        "parent_component_sha256": digest(args.weights),
        "checkpoint_sha256": digest(out),
        "quality_sha256": MODES["quality"].sha256,
        "training_source_sha256": digest(__file__),
        "bank_sha256": digest(args.bank / "bank.json"),
        "scores": scores,
        "selected": best,
        "examples": len(records) // len(candidates),
        "seconds": time.monotonic() - start,
        "rows": records,
    }
    (args.output / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(scores, flush=True)


def quadratic_terms(error, signal):
    return np.array([np.mean(error**2), np.mean(error * signal), np.mean(signal**2)])


def fit_modulation(args):
    from check_spectral_wires import fixture, projection

    from demosaic.cfa import color_indices

    start = time.monotonic()
    model, _ = build_spectral(args.weights)
    records = []
    for seed in range(196007, 196103):
        raw, blank, target, background, template, shot, read = fixture(seed)
        colors = color_indices("RGGB").cuda()[None]
        wb = raw.new_tensor([[1.45, 1, 1.92]])
        matrix = torch.eye(3, device=raw.device)[None]
        model.set_noise(shot, read)
        y, x = np.indices(raw.shape[-2:]) - 128
        field = (np.maximum(abs(x), abs(y)) < 104) & ((abs(x) > 38) | (abs(y) > 36))
        gap = (abs(x) < 20) & (abs(y) < 18)
        loss = np.zeros(3)
        with torch.inference_mode():
            for observed, truth in [(raw, target), (blank, background)]:
                a = pack(observed[:, None])
                residual, signal = model.measurements(
                    a,
                    colors,
                    None,
                    a.new_tensor(shot).reshape(1, 1, 1, 1),
                    a.new_tensor(read).reshape(1, 1, 1, 1),
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.backbone(
                        residual, a.clamp_min(0) * shot + read, colors, wb, matrix
                    )
                pred, signal = pred[0].cpu().numpy(), signal[0].cpu().numpy()
                # Normalize by wire energy so faint and bright scenes contribute equally.
                scale = max(1e-9, float(np.mean(template[:, field].var(1))))
                loss += (
                    quadratic_terms((truth - pred)[:, 16:-16, 16:-16], signal[:, 16:-16, 16:-16])
                    / scale
                )
                if observed is raw:
                    for mask, response in [(field, 1.0), (gap, 0.0)]:
                        terms = [
                            quadratic_terms(
                                response - projection(pred[c] - background[c], template[c], mask),
                                projection(signal[c], template[c], mask),
                            )
                            for c in range(3)
                        ]
                        loss += np.mean(terms, axis=0)
        records.append({"seed": seed, "terms": loss.tolist()})
    stats = np.mean([r["terms"] for r in records], axis=0)
    gain = float(np.clip(stats[1] / stats[2], 0, 3))
    data = load_file(args.weights)
    data["transfer_gain"] = torch.tensor(gain)
    out = args.output / "spectral-ca-detail.safetensors"
    save_file(
        data,
        out,
        metadata={"step": "7781", "parent": MODES["quality"].sha256, "weights": "calibrated EMA"},
    )
    receipt = {
        "seed_first": 196007,
        "training_examples": len(records) * 2,
        "seconds": time.monotonic() - start,
        "selected_gain": gain,
        "terms": stats.tolist(),
        "rows": records,
        "weights": digest(out),
        "parent": digest(args.weights),
    }
    (args.output / "modulation.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    phases = p.add_subparsers(dest="phase", required=True)
    natural = phases.add_parser(
        "readout", help="Fit optical readout on the second prepared training bank"
    )
    natural.add_argument("bank", type=Path)
    wires = phases.add_parser("modulation", help="Fit wire transfer with gap and blank controls")
    for parser in (natural, wires):
        parser.add_argument("weights", type=Path)
        parser.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "readout":
        calibrate_readout(args)
    else:
        fit_modulation(args)


if __name__ == "__main__":
    main()
