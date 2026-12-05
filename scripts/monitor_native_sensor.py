"""Score a fixed small sample of canonical observations at intermediate training checkpoints."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from demosaic.precision import ieee_fp32
from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode
from demosaic.unified_inference import load_unified
from evaluate_packed_research import CANONICAL, INDEX_SHA, _primary_batch, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if sha(CANONICAL) != INDEX_SHA:
        raise ValueError("Canonical inventory changed")
    records = json.loads(CANONICAL.read_text())["records"]
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["context"]["condition"]["name"] if r["stage"] == "photo" else r["stage"]].append(i)
    rng = np.random.default_rng(291056)
    indices = sorted(
        int(i) for v in groups.values() for i in rng.choice(v, min(8, len(v)), replace=False)
    )
    rows = defaultdict(lambda: defaultdict(list))
    digests = {}

    def add(model, r):
        name = r["stage"]
        key = "srgb_psnr" if name == "photo" else "sensor_psnr"
        score = r["metrics"][key]
        if score is not None:
            rows[name][model].append(score)
            if name == "photo":
                rows[r["condition"]][model].append(score)

    hashes = {records[i]["arrays"]["sha256"] for i in indices}
    for name, run in (("Quality", "full-corpus-long100k-primary-v1"), ("V7", "unified-frame-v7")):
        d = Path("docs/results") / run
        # Score controls from the identical frozen rows when available.
        pp = d / "primary-rows.jsonl.gz"
        if not pp.exists():
            continue
        rec = json.loads((d / "primary.json").read_text())
        if sha(pp) != rec["observations_sha256"]:
            raise ValueError("Control rows changed")
        digests[name] = sha(pp)
        with gzip.open(pp, "rt") as f:
            for line in f:
                v = json.loads(line)
                if v["input_sha256"] in hashes:
                    add(name, v)
    if "Quality" not in digests:
        cache = Path(".cache/unified-v10/monitor-quality.json")
        digest = mode_digest("quality")
        if cache.exists():
            data = json.loads(cache.read_text())
            if (data["checkpoint"], data["inventory"], data["indices"]) != (
                digest,
                INDEX_SHA,
                indices,
            ):
                raise ValueError("Incompatible Quality control")
        else:
            net = load_mode("quality", checkpoint_path("quality"), digest)[0]
            control = []
            with torch.inference_mode(), ieee_fp32():
                for i in indices:
                    r = records[i]
                    if sha(r["arrays"]["path"]) != r["arrays"]["sha256"]:
                        raise ValueError("Control observation changed")
                    control.extend(_primary_batch(net, r))
            data = dict(checkpoint=digest, inventory=INDEX_SHA, indices=indices, rows=control)
            cache.parent.mkdir(exist_ok=True, parents=True)
            cache.write_text(json.dumps(data) + "\n")
            del net
        for v in data["rows"]:
            add("Quality", v)
        digests["Quality"] = sha(cache)
    model, binding, _ = load_unified(a.checkpoint, sha(a.checkpoint))
    samples = []
    with torch.inference_mode(), ieee_fp32():
        for i in indices:
            r = records[i]
            if sha(r["arrays"]["path"]) != r["arrays"]["sha256"]:
                raise ValueError("Observation changed")
            for sample in _primary_batch(model, r):
                samples.append(sample)
                add("candidate", sample)
    means = {
        key: {label: float(np.mean(scores)) for label, scores in results.items()}
        for key, results in rows.items()
    }
    a.output.write_text(
        json.dumps(
            dict(
                scope="development subset of canonical batches, observation means",
                inventory=INDEX_SHA,
                indices=indices,
                controls=digests,
                checkpoint=binding,
                evaluator=sha(__file__),
                means=means,
                rows=samples,
            ),
            indent=2,
        )
        + "\n"
    )
    print({k: means[k] for k in ("photo", "known", "unseen")}, flush=True)


if __name__ == "__main__":
    main()
