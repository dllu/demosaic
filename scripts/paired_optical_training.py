"""One latent scene viewed through an ideal and an aberrated lens at identical native sites."""

import torch
from torch.nn import functional as F

from demosaic.ca_optics import optical_blur
from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.data import camera_pair
from demosaic.unified_gat import signed_gat
from coupled_sensor_training import coupled_observation
from unified_training_optics import training_lens


def optical_pair(photo, requested_size, generator, shot, read):
    """Integrate the two optical images before sampling either Bayer exposure."""
    n, h, w, _ = photo.shape
    size = min(requested_size, (min(h, w) // 16) * 8)
    if size < 32:
        raise ValueError("Optical training requires a 64-pixel or larger source")
    device = photo.device

    def draw(*shape):
        return torch.rand(n, *shape, device=device, generator=generator)

    def twice(x):
        return torch.cat((x, x))

    y, x = (
        int(torch.randint(v - 2 * size + 1, (), generator=generator, device=device)) for v in (h, w)
    )
    rgb = photo[:, y : y + 2 * size, x : x + 2 * size].permute(0, 3, 1, 2).float() / 65535
    wb = torch.exp2(-0.55 + 2.45 * draw(3))
    wb[:, 1] = 1
    inverse = draw(3, 3) * (0.1 + 0.22 * draw(1, 1))
    inverse = inverse + torch.diag_embed(1 - inverse.sum(2))
    exposure = torch.where(draw(1, 1, 1) < 0.45, 1, torch.exp2(-3.5 + 6.5 * draw(1, 1, 1)))
    radiance, _ = camera_pair(rgb * exposure, inverse, wb, reconstruct_highlights=True)
    warp, prior, available, true_field = training_lens(
        n, size, generator, device=device, return_truth=True
    )
    # Photographic targets retain their measured shading and integrated subpixel edges.
    # Sample the common optical floor and excess color blur in native pixel units.
    floor = 0.45 * draw(1)
    target_sigma = (floor - 0.35).clamp_min(0)
    extra = (0.2 + 1.35 * draw(3)) * draw(1)
    sigma = (floor.square() + extra.square()).sqrt()
    truth = F.avg_pool2d(optical_blur(radiance, target_sigma.expand(-1, 3)), 2)
    blurred = F.avg_pool2d(warp(optical_blur(radiance, sigma)), 2)
    colors = torch.stack([color_indices(p, device=device) for p in PATTERNS])[
        torch.randint(4, (n,), generator=generator, device=device)
    ]
    expectation = mosaic(torch.cat((truth, blurred)), twice(colors)).clamp_min(0)
    shot, read = (truth.new_full((2 * n,), v) for v in (shot, read))
    raw = coupled_observation(expectation, shot, read, generator, states=2)
    relative_sigma = (sigma.square() - target_sigma.square()).clamp_min(0).sqrt()
    widths = torch.cat((torch.zeros_like(relative_sigma), relative_sigma))
    return dict(
        domain="optical",
        mask=None,
        target=twice(truth),
        colors=twice(colors),
        wb=twice(wb),
        matrix=twice(inverse.inverse()),
        shot=shot,
        read=read,
        raw=raw.clamp(-0.03, 1),
        detector_expectation=expectation,
        optical_pair=True,
        field=torch.cat((torch.zeros_like(prior), prior)),
        truth_field=torch.cat((torch.zeros_like(true_field), true_field)),
        sensor_frame=twice(warp.sensor_frame),
        available=twice(available),
        sigma=widths,
        blur_prior=torch.where(twice(draw(1) < 0.4), widths, -1),
    )


def optical_pair_risk(z, batch):
    """Penalize excess local restoration error introduced by the second optical path."""
    ideal, optical = z.chunk(2)
    truth = signed_gat(batch["target"], batch["shot"], batch["read"]).chunk(2)[0]
    ideal, optical, truth = (v[..., 10:-10, 10:-10] for v in (ideal, optical, truth))
    # The ideal exposure gives a noise-dependent difficulty estimate. All gradients
    # come from comparison with the same independently known radiance target.
    total = []
    for width in (1, 3, 7):

        def band(x):
            return (
                x
                if width == 1
                else x - F.avg_pool2d(x, width, 1, width // 2, count_include_pad=False)
            )

        ideal_error, optical_error = (band(v - truth).square() for v in (ideal, optical))

        def energy(e):
            return F.avg_pool2d(e, 12, 8)

        floor = (
            energy(ideal_error.detach())
            + (0.0015 + 0.17 * batch["shot"][: len(ideal)].sqrt())[:, None, None, None].square()
        )
        total.append(torch.log1p(energy(optical_error) / floor).mean())
    return torch.stack(total).mean()
