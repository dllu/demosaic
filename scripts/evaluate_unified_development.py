"""Monitor independent held-out optical, ordinary and weak-wire scenes during scratch training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import sha
from train_supported_ca import wire_batch
from unified_training_data import native

from demosaic.ca_optics import observe
from demosaic.cfa import pack
from demosaic.precision import ieee_fp32
from demosaic.release_models import checkpoint_path
from demosaic.restore import load_mode
from demosaic.unified_inference import load_unified


def scores(rgb, truth, wire):
    cut = (..., slice(12, -12), slice(12, -12))
    out, target = rgb[cut], truth[cut]
    mse = (out - target).square().mean().clamp_min(1e-15)
    metrics = {"linear_psnr": float(-10 * mse.log10()), "rgb_rms_dn16": float(mse.sqrt() * 65535)}
    if wire:
        high = lambda x: x - torch.nn.functional.avg_pool2d(x, 19, 1, 9, count_include_pad=False)
        signal = high(target)
        estimated = high(out)
        metrics["signed_transfer"] = float(
            (signal * estimated).sum() / signal.square().sum().clamp_min(1e-12)
        )
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("weights", nargs="*", type=Path)
    ap.add_argument("--controls", action="store_true")
    args = ap.parse_args()
    models = {}
    if args.controls:
        for name, f in [
            ("quality", checkpoint_path("quality")),
            ("spectral-ca", Path("src/demosaic/weights/spectral-ca-optical-joint.safetensors")),
        ]:
            models[name] = (load_mode(name, f, sha(f))[0], sha(f))
    for p in args.weights:
        models[p.stem] = (load_unified(p, sha(p))[0], sha(p))
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    man = Path(cfg["manifest"])
    assert sha(man) == cfg["manifest_sha256"]
    sources = {
        r["id"]: r
        for r in map(json.loads, man.read_text().splitlines())
        if r["split"] == "val" and min(r["shape"][:2]) >= 240
    }
    skipped = set()
    exclusions = {}
    for f in [
        "direct-ca-v1/optical.json",
        "spectral-ca-measured-v1/headroom.json",
        "spectral-ca-chromatic-v5/repeat-snr.json",
        "spectral-ca-boundary-v1/confirm-snr-plan.json",
        "full-corpus-long100k-primary-v1/primary.json",
        "ca-optical-joint-v1/field-optics.json",
    ]:
        p = Path("docs/results") / f
        a = json.loads(p.read_text())
        exclusions[f] = sha(p)
        skipped.update(a.get("source_averages", {}))
        skipped.update(
            r.get("source_id", r.get("id")) for r in a.get("rows", []) + a.get("fresh_rows", [])
        )
    rng = np.random.default_rng(681203)
    ids = rng.choice(sorted(sources.keys() - skipped), 32, replace=False)
    rows = []
    with torch.inference_mode(), ieee_fp32():
        for i, ident in enumerate(ids):
            src = sources[ident]
            p = man.parent / src["cache"]
            assert sha(p) == src["cache_sha256"]
            im = np.load(p, mmap_mode="r")
            y, x = [int(rng.integers(v - 240 + 1)) for v in im.shape[:2]]
            scene = torch.from_numpy(im[y : y + 240, x : x + 240].copy()).cuda().int()[None]
            for j, kind in enumerate(("native", "CA prior", "blind CA", "weak wires")):
                seed = 458190 + i * 3 + min(j, 1)
                gen = torch.Generator(device="cuda").manual_seed(seed)
                shot, read = ((1e-5, 2e-9), (0.00016, 8e-8), (0.0012, 3.2e-6))[i % 3]
                field = None
                if j == 0:
                    raw, c, w, gt = native(scene, 128, gen, shot, read)
                elif j == 3:
                    raw, c, w, _, gt, shot, read, _ = wire_batch(seed, 1, 160, background=scene)
                else:
                    obs, field, c, w, _, _, gt = observe(
                        scene,
                        gen,
                        size=96,
                        noise_profile=(shot, read),
                        target_sigma_subtract=0.45,
                        target_headroom=True,
                        complex_lens=True,
                    )
                    raw = pack(obs[:, None])
                    if j == 2:
                        field = None
                out = {}
                for label, (net, _) in models.items():
                    net.set_noise(shot, read)
                    kwargs = {"lens_offsets": field} if label != "quality" else {}
                    pred = net(
                        raw,
                        raw.clamp_min(0) * shot + read,
                        c,
                        w,
                        torch.eye(3, device="cuda")[None],
                        **kwargs,
                    )
                    out[label] = scores(pred, gt, j == 3)
                rows.append(
                    {
                        "id": ident,
                        "kind": kind,
                        "noise": [shot, read],
                        "seed": seed,
                        "raw_sha256": hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),
                        "metrics": out,
                    }
                )
    summary = {}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        case = [r for r in rows if r["kind"] == kind]
        summary[kind] = {
            name: {
                m: float(np.mean([r["metrics"][name][m] for r in case]))
                for m in case[0]["metrics"][name]
            }
            for name in models
        }
    args.output.write_text(
        json.dumps(
            {
                "code_sha256": sha(Path(__file__)),
                "excluded": exclusions,
                "checkpoints": {k: v[1] for k, v in models.items()},
                "summary": summary,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
