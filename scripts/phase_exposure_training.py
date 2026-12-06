"""Four subpixel translations of one photographed surface, integrated on a fixed Bayer grid."""

import torch
from torch.nn import functional as F

from demosaic.data import camera_pair
from demosaic.unified_gat import signed_gat
from unified_factorial_training import observe_material_states


def translated_exposures(sources, requested_size, generator, noise):
    n, h, w, _ = sources.shape
    size = min(requested_size, ((min(h, w) - 1) // 16) * 8)
    if size < 64:
        raise ValueError("Subpixel exposure supervision requires at least 129 source samples")
    dev = sources.device

    def draw(*shape):
        return torch.rand(n, *shape, generator=generator, device=dev)

    side = 2 * size
    y, x = [int(torch.randint(v - side, (), generator=generator, device=dev)) for v in (h, w)]
    rgb = sources[:, y : y + side + 1, x : x + side + 1].permute(0, 3, 1, 2).float() / 65535
    wb = torch.exp2(-0.55 + 2.45 * draw(3))
    wb[:, 1] = 1
    inverse = draw(3, 3) * (0.10 + 0.22 * draw(1, 1))
    inverse += torch.diag_embed(1 - inverse.sum(2))
    exposure = torch.exp2(-7 + 8.5 * draw(1, 1, 1))
    radiance, _ = camera_pair(rgb * exposure, inverse, wb, reconstruct_highlights=True)
    # A single oversampled step translates the exposure by half a native pixel.
    # The four targets are integrated independently before any Bayer sampling.
    views = [
        radiance[..., dy : dy + side, dx : dx + side] for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]
    batch = observe_material_states(views, size, wb, inverse, generator, noise)
    batch["translated_exposures"] = True
    return batch


def translation_differences(views):
    origin, x, y, xy = views.chunk(4)
    return torch.stack((0.5 * ((x - origin) + (xy - y)), 0.5 * ((y - origin) + (xy - x))))


def phase_response(z, batch):
    """Measure signed modulation transfer along each of two half-pixel displacements."""
    truth = batch["target"]
    pred = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    n = len(truth) // 4
    mean = truth.unflatten(0, (4, n)).mean(0)
    shot, read = (batch[k][:n, None, None, None] for k in ("shot", "read"))
    var = shot * mean.clamp_min(0) + read
    width = 48

    def pool(x):
        return F.avg_pool2d(x[..., 8:-8, 8:-8], width, width // 2)

    # Fix observability from the noiseless simulated detector, including optics,
    # missing CFA colors, clipped sites and independent shot/read uncertainty.
    detector = batch["detector_expectation"].unflatten(0, (4, n))
    variance = shot * detector.mean(0).clamp_min(0) + read + (2 / 65535) ** 2
    valid = detector.amax(0) < batch["saturation_cutoff"][:n]
    cfa = F.one_hot(batch["colors"][:n], 3).permute(0, 2, 1).float()
    samples = cfa.sum(2)[..., None, None] * (width // 2) ** 2
    floor = (2 / 65535) ** 2 + pool(var) / samples
    values = []
    for target, output, change in zip(
        translation_differences(truth),
        translation_differences(pred),
        translation_differences(batch["detector_expectation"]),
        strict=True,
    ):
        info = (change.square() * valid / variance)[..., 4:-4, 4:-4]
        info = F.avg_pool2d(info, width // 2, width // 4) * (width // 2) ** 2
        info = torch.einsum("bcp,bphw->bchw", cfa, info)
        power = pool(target.square())
        error = output - target
        cross = pool(error * target)
        signed_error = cross / (power + floor)
        support = info / (info + 12) * power / (power + floor)
        # The orthogonal error includes quadrature/phase shifts and oscillation on
        # unchanged surfaces. A pure amplitude score would miss both.
        orthogonal = (pool(error.square()) - cross.square() / (power + floor)).clamp_min(0)
        shape = torch.log1p(orthogonal / (0.15 * pool(var) + floor))
        values.append(
            (
                support
                * F.smooth_l1_loss(
                    signed_error, torch.zeros_like(signed_error), beta=0.25, reduction="none"
                )
                + 0.15 * shape
            ).mean()
        )
    return torch.stack(values).mean()
