"""One latent scene viewed through an ideal and an aberrated lens at identical native sites."""

import torch
from torch.nn import functional as F

from demosaic.ca_optics import optical_blur
from demosaic.cfa import PATTERNS, color_indices, mosaic
from demosaic.data import camera_pair
from demosaic.unified_gat import signed_gat
from coupled_sensor_training import coupled_observation
from unified_training_optics import training_lens


def shaded_boundary(rgb, generator):
    """Composite two shaded photographic surfaces with a subpixel curved boundary."""
    n, _, h, w = rgb.shape

    def draw(channels=1):
        return torch.rand(n, channels, 1, 1, device=rgb.device, generator=generator)

    # Four quadrature samples per source pixel, before lens convolution and Bayer integration.
    y, x = torch.meshgrid(
        (torch.arange(2 * h, device=rgb.device) + 0.5) / 4 - h / 4,
        (torch.arange(2 * w, device=rgb.device) + 0.5) / 4 - w / 4,
        indexing="ij",
    )
    angle = 2 * torch.pi * draw()
    along = x * angle.cos() + y * angle.sin()
    normal = y * angle.cos() - x * angle.sin()
    distance = normal - (draw() - 0.5) * h / 3 - (draw() - 0.5) * along.square() / h
    softness = 0.04 + 1.2 * draw().square()
    alpha = F.avg_pool2d(torch.sigmoid(distance / softness), 2)
    distance = F.avg_pool2d(distance, 2)
    level = torch.exp2(-5.5 + 5.2 * draw())
    tint = torch.exp2(1.6 * (draw(3) - 0.5))
    surface = rgb.flip((-1, -2))
    texture = surface / surface.mean((-2, -1), keepdim=True).clamp_min(0.006)
    surface = level * tint * torch.lerp(torch.ones_like(texture), texture, draw().square())
    # Relief and cast shadows have independent widths and amplitudes on either side.
    rim = (0.6 * draw() - 0.25) * torch.exp(-distance.clamp_min(0) / (0.5 + 4 * draw()))
    shadow = draw() * 0.65 * torch.exp(distance.clamp_max(0) / (0.7 + 6 * draw()))
    return torch.lerp(rgb * (1 - shadow), surface * (1 + rim), alpha)


def optical_pair(photo, requested_size, generator, shot, read, *, shaded=False,
                 shared_psf=False, pupil_model=None, retain_detector_rgb=False, decentered=False):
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
    if shaded:
        rgb = shaded_boundary(rgb, generator)
    wb = torch.exp2(-0.55 + 2.45 * draw(3))
    wb[:, 1] = 1
    inverse = draw(3, 3) * (0.1 + 0.22 * draw(1, 1))
    inverse = inverse + torch.diag_embed(1 - inverse.sum(2))
    exposure = torch.where(draw(1, 1, 1) < 0.45, 1, torch.exp2(-3.5 + 6.5 * draw(1, 1, 1)))
    radiance, _ = camera_pair(rgb * exposure, inverse, wb, reconstruct_highlights=True)
    warp, prior, available, true_field = training_lens(
        n, size, generator, device=device, return_truth=True, decentered=decentered
    )
    # Photographic targets retain their measured shading and integrated subpixel edges.
    # Sample the common optical floor and excess color blur in native pixel units.
    floor = 0.45 * draw(1)
    target_sigma = (floor - 0.35).clamp_min(0)
    extra = (0.2 + 1.35 * draw(3)) * draw(1)
    sigma = (floor.square() + extra.square()).sqrt()
    latent = optical_blur(radiance, target_sigma.expand(-1, 3))
    truth = F.avg_pool2d(latent, 2)
    if pupil_model == "field" and shared_psf:
        from demosaic.ca_optics import field_blur

        frame = warp.sensor_frame
        direction = frame[:, :2] + frame[:, 2:3] * (size - 1) / 2
        image = field_blur(latent, sigma, direction, generator)
    elif pupil_model is not None:
        if not shared_psf or pupil_model not in ("circular", "matched-gaussian"):
            raise ValueError("Expected circular or matched-gaussian optics on shared detector codes")
        from diffraction_training import circular_pupil_blur

        # A common aperture and pixel pitch set the optical scale for all colors.
        # The labels use the same effective channel wavelengths as RAW deployment.
        color_scale = sigma.new_tensor([0.62 / 0.54, 1.0, 0.46 / 0.54])
        sigma = sigma[:, 1:2].clamp_min(0.12) * color_scale
        image = circular_pupil_blur(latent, sigma) if pupil_model == "circular" else optical_blur(latent, sigma)
    else:
        image = optical_blur(latent if shared_psf else radiance, sigma)
    blurred = F.avg_pool2d(warp(image), 2)
    colors = torch.stack([color_indices(p, device=device) for p in PATTERNS])[
        torch.randint(4, (n,), generator=generator, device=device)
    ]
    # The same irradiance reaching the CFA can come from a soft subject in focus
    # or a sharper subject viewed through the supplied PSF. Keep the intrinsic
    # shading and pixel aperture in both targets. Only the PSF metadata differs.
    if shared_psf:
        target = torch.cat((F.avg_pool2d(image, 2), truth))
        views, fields, true_fields = twice(blurred), twice(prior), twice(true_field)
        relative_sigma = sigma
    else:
        target = twice(truth)
        views = torch.cat((truth, blurred))
        fields = torch.cat((torch.zeros_like(prior), prior))
        true_fields = torch.cat((torch.zeros_like(true_field), true_field))
        relative_sigma = (sigma.square() - target_sigma.square()).clamp_min(0).sqrt()
    expectation = mosaic(views, twice(colors)).clamp_min(0)
    shot, read = (truth.new_full((2 * n,), v) for v in (shot, read))
    raw = coupled_observation(expectation, shot, read, generator, states=2)
    widths = torch.cat((torch.zeros_like(relative_sigma), relative_sigma))
    batch = dict(
        domain="optical",
        mask=None,
        target=target,
        colors=twice(colors),
        wb=twice(wb),
        matrix=twice(inverse.inverse()),
        shot=shot,
        read=read,
        raw=raw.clamp(-0.03, 1),
        detector_expectation=expectation,
        optical_pair=True,
        shared_psf=shared_psf,
        shaded_boundary=shaded,
        field=fields,
        truth_field=true_fields,
        sensor_frame=twice(warp.sensor_frame),
        available=twice(available),
        sigma=widths,
        blur_prior=widths if shared_psf else torch.where(twice(draw(1) < 0.4), widths, -1),
    )
    if retain_detector_rgb:
        batch["detector_rgb"] = views
    return batch


def calibrated_psf_response(z, batch):
    """Fit the change in signed detail requested by a known optical width on identical codes."""
    softly_focused, restored = signed_gat(z, batch["shot"], batch["read"], inverse=True).chunk(2)
    soft, sharp = batch["target"].chunk(2)
    signal = sharp - soft
    error = (restored - softly_focused) - signal
    count = len(soft)
    shot, read = (batch[k][:count, None, None, None] for k in ("shot", "read"))
    variance = shot * soft.clamp_min(0) + read

    # The residual of the two predictions shares the entire noisy observation.
    # Use the uncertainty of the observations to discount unrecoverable contrast.
    def pool(x):
        return F.avg_pool2d(x[..., 6:-6, 6:-6], 16, 8)

    energy = pool(signal.square())
    noise = pool(variance)
    floor = noise / 16 + (2 / 65535) ** 2
    cross = pool(error * signal)
    signed = cross / (energy + floor)
    orthogonal = (pool(error.square()) - cross.square() / (energy + floor)).clamp_min(0)
    strength = energy / (energy + floor)
    amplitude = F.smooth_l1_loss(signed, torch.zeros_like(signed), beta=0.25, reduction="none")
    return (strength * amplitude + torch.log1p(orthogonal / (energy + noise + floor))).mean()


def optical_profile_risk(z, batch):
    """Penalize backtracking beyond the real profile and response on locally flat targets."""
    soft, sharp = batch["target"].chunk(2)
    focused, corrected = signed_gat(z, batch["shot"], batch["read"], inverse=True).chunk(2)
    count = len(soft)
    shot, read = (batch[k][:count, None, None, None] for k in ("shot", "read"))
    variance = shot * soft.clamp_min(0) + read
    cut = (..., slice(8, -8), slice(8, -8))
    truth_change = (sharp - soft)[cut]
    measured_change = (corrected - focused)[cut]
    noise = F.avg_pool2d(variance[cut], 16, 8) / 256 + (2 / 65535) ** 2
    power = F.avg_pool2d(truth_change.square(), 16, 8)
    mismatch = F.avg_pool2d((measured_change - truth_change).square(), 16, 8)
    # A shared observation cancels detector noise from the *target* difference.
    # Its local sample-mean uncertainty provides a finite scale for true nulls.
    flat = (noise / (noise + power) * torch.log1p(mismatch / (noise + power))).mean()

    def backward_distance(x):
        # Half the excess of path length over endpoint distance is exactly
        # the distance a scalar profile moves against its overall direction.
        variation = F.avg_pool2d(x.diff(dim=-1).abs(), (1, 8), 1) * 8
        return 0.5 * (variation - (x[..., 8:] - x[..., :-8]).abs()).clamp_min(0)

    penalties = []
    for transverse in (False, True):
        pred, target, var = (
            v.transpose(-1, -2) if transverse else v
            for v in (corrected[cut], sharp[cut], variance[cut])
        )
        high = F.max_pool2d(target, (1, 9), 1)
        span = high + F.max_pool2d(-target, (1, 9), 1)
        unit = F.avg_pool2d(var, (1, 9), 1).sqrt() + 2 / 65535
        excess = (backward_distance(pred) - backward_distance(target)).relu()
        weight = span.square() / (span.square() + 4 * unit.square())
        penalty = torch.log1p((excess / (0.03 * span + 0.15 * unit)).square())
        penalties.append((weight * penalty).sum() / weight.sum().clamp_min(1))
    return flat + torch.stack(penalties).mean()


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


def optical_envelope_risk(z, batch):
    """Supervise local extrema and slope on the exact, pre-optics integrated RGB target."""
    truth = signed_gat(batch["target"], batch["shot"], batch["read"])
    z, truth = (x[..., 8:-8, 8:-8] for x in (z, truth))
    high = F.max_pool2d(truth, 3, 1, 1)
    low = -F.max_pool2d(-truth, 3, 1, 1)
    extent = F.max_pool2d(truth, 9, 1, 4) + F.max_pool2d(-truth, 9, 1, 4)
    noise = 0.0025 + 0.20 * batch["shot"].sqrt()[:, None, None, None]
    scale = noise + 0.04 * extent
    # Near a sharp contour the 9-pixel footprint spans both surfaces. At the
    # shoulders the 3-pixel envelope still follows the shading of just one.
    weight = extent / (extent + 4 * noise)
    excursion = ((z - high).relu() + (low - z).relu()) / scale
    loss = (weight * F.smooth_l1_loss(excursion, torch.zeros_like(z), reduction="none")).mean()
    for axis in (-2, -1):
        slope = truth.diff(dim=axis)
        predicted = z.diff(dim=axis)
        unit = scale.narrow(axis, 0, slope.size(axis))
        direction = slope / (slope.abs() + unit)
        backwards = (-predicted * direction / unit).relu()
        loss = loss + 0.5 * F.smooth_l1_loss(backwards, torch.zeros_like(backwards))
    return loss
