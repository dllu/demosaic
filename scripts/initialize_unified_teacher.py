"""Transfer DRUNet hidden weights and fit the two linear interfaces on training-only teacher data."""

import argparse, json
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from fixed_qualitative import sha
from unified_training_data import predict, teacher_batch
from demosaic.pretrained_rgb import RgbRestorationTrunk
from demosaic.release_models import mode_digest, checkpoint_path
from demosaic.restore import load_mode
from demosaic.unified_gat import UnifiedGAT, signed_gat


def solve(examples, weight):
    groups = [[] for _ in range(3)]
    for i, (x, y) in enumerate(examples):
        split = (i // 8 + i % 8) % 8
        groups[0 if split < 6 else split - 5].append((x, y))

    def concatenate(group):
        return tuple(torch.cat(items).double().cuda() for items in zip(*group))

    x, y = concatenate(groups[0])
    cov = x.T @ x
    cross = x.T @ y
    del x, y
    x, val = concatenate(groups[1])
    candidates = []
    for r in (0.0001, 0.001, 0.01, 0.1):
        coef = torch.linalg.solve(
            cov + torch.eye(len(cov), device="cuda", dtype=cov.dtype) * cov.diag().mean() * r, cross
        )
        predicted = x @ coef
        scale = float(
            ((predicted * val).sum() / predicted.square().sum().clamp_min(1e-20)).clamp(0, 1)
        )
        candidates.append(
            (float((scale * predicted - val).square().mean()), r, scale, coef * scale)
        )
    _, ridge, scale, coef = min(candidates, key=lambda v: v[0])
    x, test = concatenate(groups[2])
    before = float(test.square().mean().sqrt())
    after = float((x @ coef - test).square().mean().sqrt())
    weight.copy_(coef.T.reshape_as(weight))
    return dict(
        fit_points=sum(len(x) for x, _ in groups[0]),
        validation_points=sum(len(x) for x, _ in groups[1]),
        withheld_points=len(x),
        ridge=ridge,
        scale=scale,
        withheld_initial_rmse=before,
        withheld_fitted_rmse=after,
    )


@torch.no_grad()
def fit_teacher(output, observations, donor):
    """Fit both trainable projections and save the source-bound initialization."""
    output.mkdir(parents=True, exist_ok=True)
    index = json.loads((observations / "index.json").read_text())
    torch.manual_seed(727313)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    optical = Path("src/demosaic/weights/spectral-ca-optical-joint.safetensors")
    assert (
        sha(donor) == index["quality_sha256"] == mode_digest("quality")
        and sha(optical) == index["optical_sha256"]
    )
    model = UnifiedGAT().cuda().eval().to(memory_format=torch.channels_last)
    prefix = "pretrained_rgb.network."
    state = {k[len(prefix) :]: v for k, v in load_file(donor).items() if k.startswith(prefix)}
    model.backbone.load_state_dict(state, strict=True)
    model.backbone.m_tail.weight.zero_()
    teachers = {
        k: load_mode(m, w, sha(w))[0]
        for k, m, w in [("quality", "quality", donor), ("optical", "spectral-ca", optical)]
    }
    record = dict(
        teacher_sha256=sha(donor),
        optical_sha256=sha(optical),
        teachers=sha(observations / "index.json"),
        transferred_hidden_parameters=sum(
            v.numel() for k, v in state.items() if k != "m_tail.weight"
        ),
        model=sha(Path("src/demosaic/unified_gat.py")),
        initializer=sha(Path(__file__)),
    )
    for stage in ("sensor_stem", "residual_head"):
        seen = {}
        hooks = []
        pairs = []
        g = torch.Generator(device="cuda").manual_seed(727313)

        def capture(name, observations=seen):
            def f(module, args):
                observations[name] = args[0]

            return f

        if stage == "sensor_stem":
            hooks.extend(
                [
                    model.condition.register_forward_pre_hook(capture("inputs")),
                    model.backbone.m_down1.register_forward_pre_hook(capture("initial")),
                ]
            )
            hooks.extend(
                next(
                    m for m in v.modules() if isinstance(m, RgbRestorationTrunk)
                ).m_down1.register_forward_pre_hook(capture("teacher_head"))
                for v in teachers.values()
            )
            parameter = model.condition.weight
        else:
            hooks.append(model.backbone.m_tail.register_forward_pre_hook(capture("inputs")))
            parameter = model.backbone.m_tail.weight
        try:
            for entry in index["files"]:
                b = teacher_batch(observations, entry)
                z, aux = predict(model, b)
                if stage == "sensor_stem":
                    name = entry["teacher"]
                    net = teachers[name]
                    net.set_noise(float(b["shot"][0]), float(b["read"][0]))
                    raw = b["raw"]
                    var = (
                        raw.clamp_min(0) * b["shot"][:, None, None, None]
                        + b["read"][:, None, None, None]
                    )
                    kw = {"lens_offsets": b["truth_field"]} if name == "optical" else {}
                    with torch.autocast("cuda", dtype=torch.float16):
                        net(raw, var, b["colors"], b["wb"], b["matrix"], **kw)
                    target = F.pixel_unshuffle(
                        seen["teacher_head"].float() - seen["initial"].float(), 2
                    )
                else:
                    target = (signed_gat(b["teacher"], b["shot"], b["read"]) - aux["anchor"]) / aux[
                        "span"
                    ]
                features = seen["inputs"].float()
                design = F.unfold(features, 3, padding=1).transpose(1, 2)
                h, w = target.shape[-2:]
                k = torch.arange(len(z), device="cuda")[:, None]
                y = torch.randint(5, h - 5, (len(z), 128), device="cuda", generator=g)
                x = torch.randint(5, w - 5, y.shape, device="cuda", generator=g)
                xx = design[k, y * features.shape[-1] + x].flatten(0, 1)
                yy = target.permute(0, 2, 3, 1)[k, y, x].flatten(0, 1)
                # Equalize scale between crops; an exceptionally dark or bright teacher patch must not dominate.
                normalizer = yy.square().mean().sqrt().clamp_min(0.015)
                pairs.append(((xx / normalizer).cpu(), (yy / normalizer).cpu()))
                seen.clear()
        finally:
            for h in hooks:
                h.remove()
        record[stage] = solve(pairs, parameter)
        print(stage, record[stage], flush=True)
    f = output / "warm.safetensors"
    save_file(
        {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
        f,
        metadata={
            "architecture": "UnifiedPhysicsGAT",
            "coordinates": "noise-scaled",
            "weights": "EMA",
            "step": "0",
            "donor": sha(donor),
            "initialization": "DRUNet transfer and training-only feature/output distillation",
        },
    )
    record.update(filename=f.name, sha256=sha(f))
    receipt = output / "warm.json"
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--teachers", type=Path, default=Path(".cache/unified-physics-v2/teachers"))
    args = parser.parse_args()
    fit_teacher(args.output, args.teachers, checkpoint_path("quality"))
