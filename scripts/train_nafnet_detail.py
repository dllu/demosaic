"""Source-bound post Stage 2 updates with the independently fitted read likelihood."""

import argparse
import fcntl
import json
from dataclasses import asdict
from pathlib import Path

import torch
from benchmark_sensor_backbones import ROOT, digest
from nafnet_continuation_data import CONFIG, frozen_photos, parent_endpoint, read
from nafnet_detail_data import DetailBatches, detail_risk
from safetensors.torch import load_file
from sensor_tail_training import SensorTailCalibration, fit_read_likelihood
from train_nafnet_continuation import loss, optimize
from train_native_backbone import freeze_sources

from demosaic.native_detail import DetailNAFNet

DETAIL = Path("configs/nafnet-detail.json")


def train(stage, until):
    cfg = read(DETAIL)
    data = read(CONFIG)
    plan = cfg[stage]
    torch.set_num_threads(3)
    torch.manual_seed(plan["seed"])
    torch.backends.cudnn.benchmark = False
    parent = ROOT / cfg["parent"]
    step = cfg["parent_step"]
    ck, sha, previous, meta = parent_endpoint(parent, step, cfg["parent_recipe_sha256"])
    photos, release = frozen_photos(Path(data["corpus"]), data["release"], plan["seed"])
    path = Path(data["tail_calibration"])
    fit = read(path)
    if (
        digest(path) != previous["tail_calibration_sha256"]
        or fit["training_index"] != previous["sources"]["paired"]
        or release != previous["corpus"]
        or meta.get("native_naf_tail") != "tanh"
        or meta.get("native_optical_readout") != "local-derivatives-v1"
    ):
        raise ValueError("Wrong input corpus, tail calibration or parent architecture")
    likelihood = fit_read_likelihood(fit)
    meta["native_detail_likelihood"] = json.dumps(asdict(likelihood), sort_keys=True)
    src = DetailBatches(photos, previous["sources"], SensorTailCalibration(fit, "cuda"), cfg)
    model = DetailNAFNet(likelihood)
    model.load_state_dict(load_file(ck), strict=True)
    model.optical_head.requires_grad_(False)
    impl = freeze_sources()
    recipe = {
        **plan,
        "stage": stage,
        "family": "nafnet",
        "donor": meta["donor"],
        "calibration": {k: meta[k] for k in ("sensor_radiometry", "electron_anchors")},
        "parent_ema_sha256": sha,
        "parent_run": parent.name,
        "parent_step": step,
        "parent_recipe_sha256": meta["recipe"],
        "sources": src.sources,
        "tail_calibration_sha256": digest(path),
        "negative_only": True,
        "read_likelihood": asdict(likelihood),
        "corpus": release,
        "learning_rate": "linear warmup, stable, cosine decay",
        "objective": "stage-one + flats + four-read mean and variance + signed paired strand response and leakage",
        "trainable": "full network except inherited optical head",
        "ema_decay": 0.9995,
        "optimizer": "fresh AdamW (0.9,0.99), weight decay 0.0001, clip norm 10",
        "training_source_manifest": impl["manifest"],
        "source_commit": Path("REVISION").read_text().strip(),
    }

    def extra(z, b):
        if b["domain"] in ("strand", "repeat"):
            return (0.065 if b["domain"] == "strand" else 0.10) * detail_risk(z, b)
        return 0.0

    optimize(
        model,
        recipe,
        meta,
        impl,
        plan["steps"] if until is None else until,
        src.detail,
        lambda m, b: loss(m, b, False, extra=extra),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["detail"])
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    with (ROOT / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(args.stage, args.until)
