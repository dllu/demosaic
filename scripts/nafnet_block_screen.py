"""Compare fixed-depth block selections on two disjoint sets of training crops."""

import math
import statistics
from contextlib import contextmanager

import torch
from backbone_training_data import DOMAINS
from train_nafnet_continuation import predict

from demosaic.color import render
from demosaic.directional_nafnet import block_groups
from demosaic.unified_gat import signed_gat


@contextmanager
def bypass(groups, excluded):
    saved = [(groups[g], i, groups[g][i]) for g, i in excluded]
    try:
        for group, i, _ in saved:
            group[i] = torch.nn.Identity()
        yield
    finally:
        for group, i, original in saved:
            group[i] = original


def block_ms(block, level):
    """Median eager block time at the 384 px inference shape, without host transfers."""
    x = torch.zeros(1, 64 << level, 384 >> level, 384 >> level, device="cuda")
    x = x.contiguous(memory_format=torch.channels_last)
    samples = []
    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(4):
            block(x)
        for _ in range(7):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(8):
                block(x)
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) / 8)
    return statistics.median(samples)


def score(model, batches):
    values = []
    for b in batches:
        z = predict(model, b, False)
        linear = signed_gat(z, b["shot"], b["read"], inverse=True)
        rgb = render(linear, b["wb"], b["matrix"])
        ref = render(b["target"], b["wb"], b["matrix"])
        mse = (rgb - ref)[..., 8:-8, 8:-8].square().mean((1, 2, 3))
        values.append(-10 * mse.clamp_min(1e-12).log10())
    result = torch.cat(values).mean().item()
    if not math.isfinite(result):
        raise ValueError("Nonfinite training calibration")
    return result


def retain(reference, rows):
    selection = list(reference)
    for level in (3, 4):
        blocks = [r for r in rows if r["level"] == level]
        ranked = sorted(blocks, key=lambda r: r["loss_db"] / r["ms"], reverse=True)
        selection[level] = sorted(r["index"] for r in ranked[: len(reference[level])])
    return selection


@torch.no_grad()
def screen(model, src, plan):
    """Use a disposable copy of Directional so the distillation teacher stays fixed."""
    model.set_pool_windows(plan["pool_windows"])
    groups = block_groups(model)
    reference = plan["reference_blocks"]
    # Adjacent photo slots in one 100-step cycle use different source positions.
    steps = [420001 + i for i, domain in enumerate(DOMAINS) if domain == "photo"][:16]
    batches = [src.batch(i, 0, 4, 256, 24) for i in steps]
    fit, check = batches[:8], batches[8:]
    intact = score(model, fit)
    rows = []
    for level in (3, 4):
        for i, block in enumerate(groups[level]):
            ms = block_ms(block, level)
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError("Invalid CUDA block measurement")
            with bypass(groups, [(level, i)]):
                delta = intact - score(model, fit)
            rows.append({"level": level, "index": i, "ms": ms, "loss_db": delta})
    proposal = retain(reference, rows)

    def confirm(selection):
        skip = [(k, i) for k in (3, 4) for i in range(len(groups[k])) if i not in selection[k]]
        with bypass(groups, skip):
            return score(model, check)

    old, new = confirm(reference), confirm(proposal)
    return {
        "training_steps": steps,
        "full_db": intact,
        "by_block": rows,
        "proposal": proposal,
        "reference_db": old,
        "proposal_db": new,
        "selected": proposal if new > old else reference,
    }
