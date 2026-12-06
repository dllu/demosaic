"""Long-context teacher observations and chromatic error on registered training radiance."""

from pathlib import Path

import torch
from torch.nn import functional as F

from demosaic.release_models import checkpoint_path, mode_digest
from demosaic.restore import load_mode
from demosaic.unified_gat import signed_gat
from fixed_qualitative import sha
from train_unified_materials import materials
from unified_training_data import PROFILES, native
from unified_training_optics import training_lens


def load_teachers():
    path = Path("src/demosaic/weights/spectral-ca-optical-joint.safetensors")
    assert sha(path) == "9e4d1a551566b1cd1467dc25426bd9cfff99443c9173790727b88805aab3ef79"
    return {
        k: load_mode(mode, p, h)[0].eval().requires_grad_(False)
        for k, mode, p, h in (
            ("quality", "quality", checkpoint_path("quality"), mode_digest("quality")),
            ("optical", "spectral-ca", path, sha(path)),
        )
    }


@torch.no_grad()
def teach(teacher, b, *, optical, calibrated_psf=False):
    teacher.set_noise(b["shot"], b["read"])
    raw = b["raw"]
    var = raw.clamp_min(0) * b["shot"][:, None, None, None] + b["read"][:, None, None, None]
    kw = {"lens_offsets": b["truth_field"]} if optical else {}
    if optical and calibrated_psf:
        # The simulation records the excess PSF relative to its integrated target.
        # Its per-example width is known even when the student's prior was withheld.
        kw["blur_sigma"] = b["sigma"]
    with torch.autocast("cuda", dtype=torch.float16, enabled=raw.is_cuda):
        return teacher(raw, var, b["colors"], b["wb"], b["matrix"], **kw).float()


def draw_wide(pool, step, count, rng, g, kind):
    pair = kind == "materials"
    n = count // 2 if pair else count
    scene = pool.sources.batch(step, n, rng)
    if pair:
        return materials(
            scene,
            int(rng.choice([256, 320, 384])),
            g,
            PROFILES[int(rng.integers(3, 8))],
            natural_reflectance=True,
        )
    size = min(int(rng.choice([160, 224, 256, 288])), scene.shape[1] // 8 * 8)
    shot, read = PROFILES[int(rng.integers(len(PROFILES)))]
    shot *= 2 ** rng.uniform(-0.3, 0.3)
    read *= 2 ** rng.uniform(-0.3, 0.3)
    warp, field, available, truth = training_lens(
        n, size, g, device=scene.device, return_truth=True
    )
    frame = warp.sensor_frame
    if rng.random() < 0.72:
        warp = None
        field.zero_()
        truth.zero_()
    raw, c, wb, gt, matrix = native(
        scene,
        size,
        g,
        shot,
        read,
        flat=kind == "flat",
        return_matrix=True,
        lens=warp,
        natural_exposure=True,
        sensor_radiance=True,
    )
    sigma = raw.new_zeros(n, 3)
    known = torch.rand(n, 1, device=raw.device, generator=g) < 0.45
    return dict(
        raw=raw,
        colors=c,
        wb=wb,
        target=gt,
        matrix=matrix,
        domain=kind,
        field=field,
        available=available,
        truth_field=truth,
        sigma=sigma,
        blur_prior=torch.where(known, sigma, -1),
        mask=None,
        shot=raw.new_full((n,), shot),
        read=raw.new_full((n,), read),
    )


def opponent_loss(z, b):
    """Penalize false local color in the two white-balanced opponent channels."""
    raw = signed_gat(z, b["shot"], b["read"], inverse=True)
    wb = b["wb"][:, :, None, None]
    target = b["target"]
    error = (raw - target) * wb
    chroma = error[:, (0, 2)] - error[:, 1:2]
    v = chroma[..., 8:-8, 8:-8]
    high = v - F.avg_pool2d(v, 11, 1, 5, count_include_pad=False)
    shot, read = [b[k][:, None, None, None] for k in ("shot", "read")]
    signal = target.mean((1, 2, 3), keepdim=True).clamp_min(0)
    # Include a radiance-dependent floor for bright edges and the uncertainty
    # of a low-light patch. GT retains all real chromatic wire transitions.
    unit = 0.00012 + 0.003 * signal + 0.065 * (shot * signal + read).sqrt()
    return torch.log1p(high.square().mean((1, 2, 3), keepdim=True) / unit.square()).mean()


def teacher_residual_loss(z, b):
    """Match a photographed or simulated exposure where its teacher predicts the known target."""
    teacher = signed_gat(b["teacher"], b["shot"], b["read"])
    target = signed_gat(b["target"], b["shot"], b["read"])
    interior = (..., slice(8, -8), slice(8, -8))
    pred, teach, truth = (x[interior] for x in (z, teacher, target))
    # The target remains available at every site. Suppress distillation when the teacher
    # misses real structure, including the finite wires and legitimate chromatic edges.
    local = F.avg_pool2d((teach - truth).square(), 7, 1, 3, count_include_pad=False)
    gain = 0.0001 / (0.0001 + local)
    error = ((pred - teach).square() * gain).mean((1, 2, 3))
    scale = local.mean((1, 2, 3)).detach() + 0.002**2
    return torch.log1p(error / scale).mean()
