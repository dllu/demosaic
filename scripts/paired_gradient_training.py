"""Balance the two physical acquisition tasks using the optimizer's previous metric."""

import torch


@torch.no_grad()
def balance_accumulation(optimizer, first, excluded=()):
    """Combine two microbatches at equal gradient norm in Adam's diagonal metric."""
    norms = []
    for group in optimizer.param_groups:
        ratio = group["lr"] / optimizer.param_groups[0]["lr"]
        beta = group["betas"][1]
        for p in group["params"]:
            a, b = first[p], p.grad
            if p in excluded or (a is None and b is None):
                continue
            moment = optimizer.state.get(p, {})
            if "exp_avg_sq" in moment:
                step = moment["step"]
                std = (moment["exp_avg_sq"] / (1 - beta**step)).sqrt()
                metric = ratio / (std + group["eps"])
            else:
                metric = ratio
            zero = p.new_zeros(())
            norms.append(
                torch.stack(
                    [(g.square() * metric).sum() if g is not None else zero for g in (a, b)]
                )
            )
    if not norms:
        raise ValueError("Both microbatches have empty restoration gradients")
    sizes = torch.stack(norms).sum(0).sqrt()
    # With two nonzero gradients each has nonnegative first-order descent along
    # their normalized sum in this metric, even when their mutual cosine is negative.
    w = torch.where(sizes.min() > 0, sizes[1] / sizes.sum().clamp_min(1e-30), 0.5)
    for group in optimizer.param_groups:
        for p in group["params"]:
            a, b = first[p], p.grad
            if a is None:
                if b is not None:
                    b.mul_(1 - w)
            elif b is None:
                p.grad = a.mul_(w)
            else:
                p.grad = torch.lerp(b, a, w, out=b)
    return sizes, w
