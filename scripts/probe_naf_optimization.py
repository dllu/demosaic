"""Compare matched finite AdamW trajectories from one packed NAF training state."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from demosaic.color import render
from demosaic.unified_packed_naf import PackedSensorNAF
from fixed_qualitative import sha
from naf_sensor_training import TrainingBank, draw
from train_unified_naf import loss_for, teacher_backbone
from unified_wide_training import load_teachers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--rates", type=float, nargs="+", default=[0.0003, 0.0009, 0.002])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        help="One Adam denominator epsilon per rate, retaining the source optimizer moments",
    )
    a = p.parse_args()
    if a.epsilons is not None and (
        len(a.epsilons) != len(a.rates) or any(v <= 0 for v in a.epsilons)
    ):
        p.error("Supply one positive Adam epsilon per learning rate")
    if a.batch % a.microbatch or a.microbatch % 4 or a.updates <= 0:
        p.error("Use positive update counts and complete four-state microbatches")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    state = torch.load(a.state, map_location="cpu", weights_only=True, mmap=True)
    data = Path(".cache/unified-v10/data")
    bank = {k: TrainingBank(data / k) for k in ("native", "paired")}
    bank["photo"] = TrainingBank(Path(".cache/unified-gat-v1/bank2"), "bank.json")
    for k, v in bank.items():
        if v.index_sha != state["binding"][k]:
            raise ValueError(f"Different training bank for {k}")
    teachers = load_teachers()
    context = teacher_backbone(teachers["quality"])
    model = PackedSensorNAF().cuda().to(memory_format=torch.channels_last)
    head = torch.nn.Conv2d(384, context.backbone.config.hidden_sizes[1], 1).cuda()
    params = list(model.parameters()) + list(head.parameters())
    start = state["step"]

    def batch(i, seed, n=4):
        torch.manual_seed(seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return draw(bank, i, n, 256, gen, np.random.default_rng(seed)), gen

    @torch.inference_mode()
    def validation(evaluated):
        evaluated.eval()
        result = {}
        for j in range(40):
            b, _ = batch(10024320 + j, 910782 + j)
            evaluated.set_noise(b["shot"], b["read"])
            y = evaluated(
                b["raw"],
                None,
                b["colors"],
                b["wb"],
                b["matrix"],
                lens_offsets=b["field"],
                prior_present=b["available"],
                blur_sigma=b["blur_prior"],
                sensor_frame=b.get("sensor_frame"),
            )
            linear = (y - b["target"]).square()
            if b["mask"] is not None:
                mask = b["mask"][..., 8:-8, 8:-8]
                mse = (linear[..., 8:-8, 8:-8] * mask).sum((1, 2, 3)) / mask.sum(
                    (1, 2, 3)
                ).clamp_min(1)
            else:
                error = render(y, b["wb"], b["matrix"]) - render(b["target"], b["wb"], b["matrix"])
                mse = error[..., 8:-8, 8:-8].square().mean((1, 2, 3))
            scores = -10 * mse.clamp_min(1e-14).log10()
            result.setdefault(b["domain"], []).extend(scores.tolist())
        evaluated.train()
        return {k: float(np.mean(v)) for k, v in result.items()}

    result = dict(
        state_sha256=sha(a.state),
        start=start,
        updates=a.updates,
        batch=a.batch,
        microbatch=a.microbatch,
        validation="40 disjoint fixed batches; registered sensor PSNR for paired, rendered PSNR elsewhere",
        program_sha256=sha(Path(__file__)),
        banks={k: v.index_sha for k, v in bank.items()},
        arms={},
    )
    epsilons = a.epsilons or [state["opt"]["param_groups"][0]["eps"]] * len(a.rates)
    for rate, epsilon in zip(a.rates, epsilons, strict=True):
        arm = f"{rate}-eps{epsilon}" if a.epsilons else str(rate)
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        opt = torch.optim.AdamW(params, lr=rate, weight_decay=1e-4, fused=True)
        opt.load_state_dict(state["opt"])
        opt.param_groups[0]["lr"] = rate
        opt.param_groups[0]["eps"] = epsilon
        if "baseline" not in result:
            result["baseline"] = validation(model)
        averaged = copy.deepcopy(model).eval().requires_grad_(False)
        rows = []
        t = time.monotonic()
        for j in range(a.updates):
            i = start + j
            opt.zero_grad(set_to_none=True)
            accumulation = a.batch // a.microbatch
            for micro in range(accumulation):
                b, gen = batch(i, 2431307 + 16 * i + micro * a.microbatch, a.microbatch)
                loss = loss_for(
                    model, head, teachers, context, b, i, state["binding"]["steps"], gen
                )
                (loss / accumulation).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
            w = model.native_features.weight
            before = w.detach().clone()
            deep = model.enc[-1].blocks[-1].expand.weight
            deep_before = deep.detach().clone()
            opt.step()
            # Give the trailing half of each arm equal weight. This distinguishes
            # persistent changes from the domain sampled by its final update.
            if j >= a.updates // 2:
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(averaged.parameters()),
                        [t.detach() for t in model.parameters()],
                        1 / (j - a.updates // 2 + 1),
                    )
            relative = (w.detach() - before).norm() / before.norm()
            rows.append(
                dict(
                    step=i + 1,
                    domain=b["domain"],
                    loss=loss.item(),
                    norm=norm.item(),
                    relative_stem_update=relative.item(),
                    relative_bottleneck_update=(
                        (deep.detach() - deep_before).norm() / deep_before.norm()
                    ).item(),
                )
            )
        result["arms"][arm] = dict(
            seconds=time.monotonic() - t,
            rows=rows,
            validation=validation(model),
            average_validation=validation(averaged),
        )
        a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(arm, result["arms"][arm]["validation"], flush=True)


if __name__ == "__main__":
    main()
