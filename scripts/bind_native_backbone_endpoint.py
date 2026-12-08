"""Bind a checkpoint to the exact optimizer history and training code that produced it."""

import argparse
import gzip
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from benchmark_sensor_backbones import digest
from safetensors import safe_open


def publish(path, data):
    # Independent reviews can read safetensors metadata in a different key order.
    # Preserve the original published bytes that the performance registry hashes.
    if path.is_file() and json.loads(path.read_text()) == data:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def copy_verified(source, destination, expected):
    if digest(source) != expected:
        raise ValueError(f"Frozen source changed: {source}")
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f"Archived source differs: {destination}")
    else:
        destination.parent.mkdir(exist_ok=True, parents=True)
        tmp = destination.with_suffix(".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(destination)


def bind(checkpoint, directory, experiment, *, update_budget=None):
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads(checkpoint.with_suffix(".json").read_text())
    recipe_path = checkpoint.parent / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    sha = digest(checkpoint)
    step = snapshot["step"]
    budget = recipe["steps"] if update_budget is None else update_budget
    if not step <= budget <= recipe["steps"]:
        raise ValueError("Training budget is inconsistent with the checkpoint and LR schedule")
    with safe_open(checkpoint, framework="pt") as f:
        metadata = dict(sorted(f.metadata().items()))
    if (
        sha != snapshot["sha256"]
        or digest(recipe_path) != snapshot["recipe"]
        or metadata["recipe"] != snapshot["recipe"]
        or int(metadata["step"]) != step
        or metadata["weights"] != "EMA"
        or metadata["donor"] != recipe["donor"]
    ):
        raise ValueError("Training snapshot, exported weight metadata or recipe changed")
    counts = Counter()
    lines = 0
    fingerprint = hashlib.sha256()
    history = directory / "updates.jsonl.gz"
    tmp = history.with_suffix(".tmp")
    with (
        (checkpoint.parent / "updates.jsonl").open("rb") as log,
        tmp.open("wb") as file,
        gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as compressed,
    ):
        for line in log:
            if lines == step:
                break
            row = json.loads(line)
            lines += 1
            if row["step"] != lines or row["examples"] != lines * recipe["batch"]:
                raise ValueError("Missing or repeated optimizer update")
            counts[row["domain"]] += recipe["batch"]
            compressed.write(line)
            fingerprint.update(line)
    if lines != step or sum(counts.values()) != snapshot["examples"]:
        raise ValueError("Optimizer history incomplete")
    tmp.replace(history)
    segments = [
        s
        for s in map(json.loads, (checkpoint.parent / "segments.jsonl").read_text().splitlines())
        if s["from"] < step
    ]
    if segments and segments[0]["from"] == 50 and recipe["family"] == "xrestormer":
        # Source archiving was added while this first segment was running.
        first = checkpoint.parent / "xrestormer-000050.safetensors"
        first_sha = "a10a5a06c430356097f6425abd1d783229028683a36efd405b9b74a1c04dfd2d"
        if digest(first) != first_sha:
            raise ValueError("Unrecognized initial X-Restormer segment")
        evidence = first.with_suffix(".json")
        first_record = json.loads(evidence.read_text())
        if first_record["sha256"] != first_sha or first_record["recipe"] != snapshot["recipe"]:
            raise ValueError("Initial X-Restormer receipt differs")
        copy_verified(evidence, directory / "initial-50.json", digest(evidence))
        segments.insert(
            0,
            {
                "from": 0,
                "until": 50,
                "implementation": None,
                "checkpoint_sha256": first_sha,
                "receipt_sha256": digest(evidence),
                "source_coverage": "The initial 50 updates predate per-segment source archives. The EMA, training recipe and all 50 optimizer records are preserved.",
            },
        )
    if not segments or segments[0]["from"] != 0:
        raise ValueError("Missing training start")
    archives = {}
    forward_evidence = {}
    for i, seg in enumerate(segments):
        end = segments[i + 1]["from"] if i + 1 < len(segments) else step
        if not seg["from"] <= end <= seg["until"]:
            raise ValueError("Training segments have a gap")
        seg["through"] = end
        proof = seg.get("forward_batch_evidence")
        if proof and proof not in forward_evidence:
            origin = Path("docs/results/v11-backbone-gate0") / (
                checkpoint.parent.name + "-forward-batch-192.json"
            )
            dst = directory / "sources" / f"forward-batch-{proof}.json"
            copy_verified(origin, dst, proof)
            evidence = json.loads(dst.read_text())
            if not evidence["use_eight"] or evidence["recipe_sha256"] != snapshot["recipe"]:
                raise ValueError("Grouped-forward evidence belongs to a different recipe")
            forward_evidence[proof] = str(dst.relative_to(directory))
        impl = seg["implementation"]
        if impl is None:
            continue
        key = impl["manifest"]
        origin = Path(impl["archive"])
        destination = (
            directory / "training-source.tar.xz"
            if key == snapshot["implementation"]["manifest"]
            else directory / "sources" / f"{key}.tar.xz"
        )
        copy_verified(origin, destination, impl["archive_sha256"])
        archives[key] = {
            "file": str(destination.relative_to(directory)),
            "sha256": impl["archive_sha256"],
        }
    endpoint_code = snapshot["implementation"]
    origin = Path(endpoint_code["archive"])
    sources = json.loads(origin.with_suffix(".json").read_text())
    if (
        hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        != endpoint_code["manifest"]
    ):
        raise ValueError("Training module manifest changed")
    copy_verified(origin, directory / "training-source.tar.xz", endpoint_code["archive_sha256"])
    training = {
        "experiment": experiment,
        "checkpoint_sha256": sha,
        "step": step,
        "examples": snapshot["examples"],
        "full_schedule_complete": snapshot["complete"],
        "planned_optimizer_updates": budget,
        "planned_examples": budget * recipe["batch"],
        "optimizer_budget_complete": step == budget,
        "training_seconds": snapshot["active_seconds"],
        "training_time_scope": "Active optimizer segments including data preparation, forward/backward, AdamW and periodic saves",
        "initialization_donor_sha256": recipe["donor"],
        "weights": "EMA",
        "recipe": recipe,
        "counts": dict(counts),
        "segments": segments,
        "source_archives": archives,
        "updates_sha256": fingerprint.hexdigest(),
        "compressed_updates_sha256": digest(history),
        "binding": {"sources": sources, "source": endpoint_code["archive_sha256"]},
    }
    if "parent_ema_sha256" in recipe:
        if metadata.get("parent_ema_sha256") != recipe["parent_ema_sha256"]:
            raise ValueError("Continuation parent differs from the exported EMA")
        training["parent_ema_sha256"] = recipe["parent_ema_sha256"]
    if forward_evidence:
        training["forward_batch_evidence"] = forward_evidence
    if "headfit_sha256" in recipe:
        fit = (
            checkpoint.parent.parent
            / "warm-calibration"
            / f"{recipe['family']}-{recipe['naf_tail']}.json"
        )
        copy_verified(fit, directory / "head-calibration.json", recipe["headfit_sha256"])
        copy_verified(
            fit.with_suffix(".safetensors"),
            directory / "initial-rgb-head.safetensors",
            recipe["head_weight_sha256"],
        )
        training["rgb_initialization"] = {
            "fit": "head-calibration.json",
            "weights": "initial-rgb-head.safetensors",
        }
    trainpath = directory / "training.json"
    publish(trainpath, training)
    return {
        **snapshot,
        "archive": str(checkpoint.resolve()),
        "checkpoint_sha256": sha,
        "metadata": metadata,
        "training_receipt_sha256": digest(trainpath),
        "training_source_sha256": endpoint_code["archive_sha256"],
        "training_log_sha256_at_review": fingerprint.hexdigest(),
        "inference_policy": {
            "primary": "CUDA IEEE FP32, one exposure, zero lens prior",
            "fixed": "CUDA FP16, 512/128, batch two, automatic embedded CA prior",
            "calibrated_plaque": "frozen full-sensor radial field, 512/128, batch two",
        },
        "reference_checkpoint": recipe.get(
            "parent_ema_sha256", "037b600b2847bffae3ef5df0df3bc12f2a4eb6b3d67ddc0a246b2f5873c6ba4b"
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("experiment")
    ap.add_argument(
        "--update-budget", type=int, help="Pilot budget on the checkpoint's full LR schedule"
    )
    a = ap.parse_args()
    publish(
        a.directory / "checkpoint.json",
        bind(a.checkpoint, a.directory, a.experiment, update_budget=a.update_budget),
    )


if __name__ == "__main__":
    main()
