"""Independent exposures of two finite materials, with both, either, or neither present."""

import torch
from torch.nn import functional as F

from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.unified_gat import signed_gat
from train_unified_materials import materials
from demosaic.ca_optics import optical_blur
from unified_training_optics import training_lens


def factorial_materials(
    scene, size, g, noise, *, separate_colors=False, independent_occlusions=False
):
    base, wire, first, second, wb, inv, *unobstructed = materials(
        scene,
        size,
        g,
        noise,
        natural_reflectance=True,
        return_layers=True,
        independent_occlusions=independent_occlusions,
    )
    dev = scene.device
    n = len(scene)

    def draw(*shape):
        return torch.rand((n, *shape), device=dev, generator=g)

    # Independent finite gaps expose whether one family continues through a missing segment.
    axis = (torch.arange(2 * size, device=dev) + 0.5) / (2 * size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    def opening(opacity):
        cx, cy = draw(1, 1), draw(1, 1)
        radius = 0.04 + 0.19 * draw(1, 1)
        distance = ((x - cx).square() + (y - cy).square()).sqrt() - radius
        mask = (0.5 + 2 * size * distance).clamp(0, 1)
        return opacity * torch.where(draw(1, 1) < 0.55, mask, 1)[:, None]

    first, second = opening(first), opening(second)
    second_wire = wire
    if separate_colors:
        # Sample the second material's reflected spectrum in linear scene RGB.
        # The camera's positive mixing matrix and WB give the actual sensor
        # responses. Different paints can have opposite contrast in R and G.
        patch = F.adaptive_avg_pool2d(scene.permute(0, 3, 1, 2).float(), 4)
        locations = torch.randint(16, (n,), device=dev, generator=g)
        reflectance = patch.flatten(2)[torch.arange(n, device=dev), :, locations]
        reflectance = reflectance / reflectance.mean(1, keepdim=True).clamp_min(1)
        mixing = 2 ** (4 * (draw(3) - 0.5))
        reflectance = torch.where(draw(1) < 0.5, reflectance, mixing)
        sensor_color = (inv @ reflectance[:, :, None]).squeeze(2) / wb
        sensor_color = sensor_color / sensor_color.mean(1, keepdim=True).clamp_min(1e-6)
        painted = wire.mean(1, keepdim=True) * sensor_color[:, :, None, None]
        second_wire = torch.where(draw(1, 1, 1) < 0.5, painted, wire)
    one, two = torch.lerp(base, wire, first), torch.lerp(base, second_wire, second)
    images = [base, one, two, torch.lerp(one, second_wire, second)]
    return observe_material_states(images, size, wb, inv, g, noise, unobstructed)


def observe_material_states(images, size, wb, inv, g, noise, unobstructed=()):
    """Integrate and sample four counterfactual radiance fields through the same lens."""
    n, dev = len(wb), wb.device

    def draw(*shape):
        return torch.rand((n, *shape), device=dev, generator=g)

    warp, prior, known, truth = training_lens(n, size, g, device=dev, return_truth=True)
    sigma = (0.16 + 1.5 * draw(1)) * (0.82 + 0.36 * draw(3))
    psf = torch.where(draw(1) < 0.55, sigma * (0.8 + 0.4 * draw(1)), -1)
    colors = torch.stack([color_indices(p, device=dev) for p in PATTERNS])[
        torch.randint(4, (n,), device=dev, generator=g)
    ]
    latent = torch.cat([F.avg_pool2d(image, 2) for image in images])
    means = torch.cat(
        [mosaic(F.avg_pool2d(warp(optical_blur(image, sigma)), 2), colors) for image in images]
    )
    shot, read = noise
    raw = torch.poisson(means.clamp_min(0) / shot, generator=g) * shot
    raw += torch.randn(raw.shape, device=dev, generator=g) * read**0.5

    def four(t):
        return torch.cat([t] * 4)

    return dict(
        raw=(raw.clamp(-0.03, 1) * 65535).round() / 65535,
        colors=four(colors),
        wb=four(wb),
        matrix=four(inv.inverse()),
        target=latent,
        mask=None,
        shot=raw.new_full((4 * n,), shot),
        read=raw.new_full((4 * n,), read),
        field=four(prior),
        truth_field=four(truth),
        available=four(known),
        blur_prior=four(psf),
        sigma=four(sigma),
        sensor_frame=four(warp.sensor_frame),
        domain="factorial",
        detector_expectation=means,
        **(
            {"unobstructed_opacity": F.avg_pool2d(torch.cat(unobstructed, 1), 2)}
            if unobstructed
            else {}
        ),
    )


def coherent_loss(z, batch):
    """Fit both latent directions jointly, including their known absence on blank exposures."""
    linear = signed_gat(z, batch["shot"], batch["read"], inverse=True)
    truth = batch["target"]
    states = truth.reshape(4, -1, *truth.shape[1:])
    # Half the sum of the conditional differences gives both finite opacities their
    # physical attenuation at crossings. The two templates add to the complete intervention.
    t1 = ((states[1] - states[0]) + (states[3] - states[2])) * 0.5
    t2 = ((states[2] - states[0]) + (states[3] - states[1])) * 0.5

    def band(v):
        return (v - F.avg_pool2d(v, 13, 1, 6, count_include_pad=False))[..., 8:-8, 8:-8]

    def pool(v):
        return F.avg_pool2d(v, 64, 32)

    a, b = band(t1), band(t2)
    aa, bb, ab = pool(a.square()), pool(b.square()), pool(a * b)
    shot = batch["shot"][: len(a), None, None, None]
    read = batch["read"][: len(a), None, None, None]
    # Use the expected photon and read variance in each channel. A 64×64 window
    # contains at least 1024 measured sites of each color, including on blank acquisitions.
    variance = pool((shot * states[0].clamp_min(0) + read)[..., 8:-8, 8:-8])
    floor = variance / 1024 + (2 / 65535) ** 2
    determinant = (aa + floor) * (bb + floor) - ab.square()
    error = band(linear - truth).reshape(4, *a.shape)

    def project(t):
        return pool((error * t).flatten(0, 1)).reshape(4, *aa.shape)

    ae, be = project(a), project(b)
    da = ((bb + floor) * ae - ab * be) / determinant.clamp_min(1e-20)
    db = ((aa + floor) * be - ab * ae) / determinant.clamp_min(1e-20)
    # Condition on observable power after removing the other family. The null
    # still contributes when the matching template is observable in the other exposure.
    wa = (aa - ab.square() / (bb + floor)).clamp_min(0)
    wb = (bb - ab.square() / (aa + floor)).clamp_min(0)
    detector = batch["detector_expectation"].reshape(4, len(a), 4, *batch["raw"].shape[-2:])
    cfa = F.one_hot(batch["colors"][: len(a)], 3).permute(0, 2, 1).float()
    detector_variance = shot * detector.mean(0).clamp_min(0) + read + 1e-10
    unsaturated = detector.max(0).values < batch["saturation_cutoff"][: len(a)]

    def confidence(v):
        centered = v - F.avg_pool2d(v, 7, 1, 3, count_include_pad=False)
        power = (centered.square() * unsaturated / detector_variance)[..., 4:-4, 4:-4]
        information = torch.einsum("bcp,bphw->bchw", cfa, F.avg_pool2d(power, 32, 16) * 1024)
        return information / (information + 12)

    obs_a = confidence(((detector[1] - detector[0]) + (detector[3] - detector[2])) * 0.5)
    obs_b = confidence(((detector[2] - detector[0]) + (detector[3] - detector[1])) * 0.5)

    def penalty(dx):
        return 2 * (torch.sqrt(1 + dx.square()) - 1)

    total = (
        penalty(da) * wa / (wa + 6 * floor) * obs_a + penalty(db) * wb / (wb + 6 * floor) * obs_b
    )
    return total.mean()
