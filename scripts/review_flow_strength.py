"""Trace fidelity versus detail on the fixed photographic, occluded-mesh and flat fixtures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import probe_scene_exposure as exposure
import torch
from evaluate_packed_research import sha
from review_fast_scene import crop, mesh_response, source_pixels

from demosaic.cfa import unpack
from demosaic.inference import load_checkpoint, restore_tiled
from demosaic.scene_data import SceneRecipe, observe_scene
from demosaic.unfolded_flow import attach_flow


def run(parent, component, out):
    model, state = load_checkpoint(parent, "cuda")
    binding = state["loaded_sha256"]
    del state
    attach_flow(model, binding, component)
    torch.set_num_threads(2)
    rows = []
    configs = [(0, 1), (0.25, 1), (0.5, 2), (1, 1), (1, 2), (1, 3), (1, 4)]
    for i, row in enumerate(
        json.loads(Path("docs/results/scene-detail-v2/scores.json").read_text())["rows"]
    ):
        obs = observe_scene(source_pixels(row, i // 4), SceneRecipe(**row["recipe"]))
        raw = unpack(obs.packed[None])[0, 0]
        gt = crop(obs.target, row["roi"])
        scores = {}
        for strength, steps in configs:
            model.flow_steps, model.flow_alpha = steps, strength
            image, _ = restore_tiled(
                model,
                raw,
                obs.colors,
                shot=obs.recipe.shot,
                read=obs.recipe.read,
                wb=obs.wb,
                matrix=obs.matrix,
                roi=row["roi"],
                device="cuda",
                tile=512,
                batch_size=4,
                precision="float16",
                overlap=64,
            )
            stats = exposure.metrics(image, gt, obs.wb, obs.matrix, row["display"])
            if row["kind"] == "mesh":
                stats.update(mesh_response(image, gt, row["roi"], i // 4 + 96))
            scores[f"{strength:g}/{steps}"] = stats
        rows.append({"id": row["id"], "kind": row["kind"], "scores": scores})
    means = defaultdict(dict)
    for kind in {r["kind"] for r in rows}:
        subset = [r["scores"] for r in rows if r["kind"] == kind]
        for k, scores in subset[0].items():
            means[k][kind] = {
                metric: float(np.mean([row[k][metric] for row in subset])) for metric in scores
            }
    out.write_text(
        json.dumps(
            {
                "parent_sha256": binding,
                "flow_sha256": sha(component),
                "source_sha256": sha("docs/results/scene-detail-v2/scores.json"),
                "means": means,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("component", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.parent, a.component, a.output)
