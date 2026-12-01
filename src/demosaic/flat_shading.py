"""Fit smooth shading to noise-consistent regions of the native Bayer frame."""

import numpy as np
import torch
import torch.nn.functional as F


def _flat_field(raw, colors, shot, read):
    """Fit and composite noise-consistent affine fields over 256, 512 and 1024 pixels."""
    h, w = raw.shape
    if min(h, w) < 256:
        return None
    packed = F.pixel_unshuffle(raw[None, None, : h // 2 * 2, : w // 2 * 2], 2)
    blocks = F.avg_pool2d(packed, 4, 4)
    field = _fit_field(blocks, colors, shot, read, 32)
    for n in (64, 128):
        if n > min(blocks.shape[-2:]):
            break
        large = _fit_field(blocks, colors, shot, read, n)
        field = large + field * (1 - large[:, 3:])
    return F.pad(field, (0, 1, 0, 1), mode="replicate")


def _fit_field(blocks, colors, shot, read, n, measured_variance=None):
    step = n // 2
    patches = blocks.unfold(2, n, step).unfold(3, n, step)
    z = torch.arange(n, device=blocks.device, dtype=blocks.dtype) - (n - 1) / 2
    center = patches.mean((-1, -2), keepdim=True)
    dx = (patches * z).mean((-1, -2), keepdim=True) / z.square().mean()
    dy = (patches * z[:, None]).mean((-1, -2), keepdim=True) / z.square().mean()
    fit = center + dx * z + dy * z[:, None]
    residual = patches - fit
    var = (shot * fit.clamp_min(0) + read + 1.0e-12) / 16
    if measured_variance is not None:
        measured = measured_variance.unfold(2, n, step).unfold(3, n, step)
        var = torch.minimum(var, measured / 16).clamp_min(1e-12)
    valid = (fit.amin((-1, -2)) >= 0) & (fit.amax((-1, -2)) < 0.9)
    # Reject excess total or localized residual energy at three block sizes.
    for k in (1, 2, 4):
        if n // k < 2:
            break
        shape = (*residual.shape[:-2], n // k, k, n // k, k)
        error = residual.reshape(shape).sum((-3, -1)).square() / var.reshape(shape).sum((-3, -1))
        dof = (n // k) ** 2 - 3
        valid &= (error.sum((-1, -2)) <= dof + 5 * (2 * dof) ** 0.5) & (error.amax((-1, -2)) <= 30)
    # Correct the half-pixel offset of each physical phase before merging greens.
    phases = torch.arange(4, device=blocks.device).reshape(1, 4, 1, 1, 1, 1)
    fit = fit - dx * ((phases % 2) - 0.5) / 8 - dy * ((phases // 2) - 0.5) / 8
    rgb = torch.stack(
        [fit[:, [i for i, c in enumerate(colors) if c == color]].mean(1) for color in range(3)], 1
    )
    taper = (torch.pi * (z + n / 2) / n).sin().square()
    weight = valid.all(1, keepdim=True)[..., None, None] * (taper * taper[:, None])
    planes = torch.cat((rgb * weight, weight), 1)
    columns = planes.permute(0, 1, 4, 5, 2, 3).reshape(1, 4 * n * n, -1)
    return F.fold(columns, blocks.shape[-2:], n, stride=step)


def correct_flat_shading(rgb, raw, colors, shot, read, *, origin, device):
    """Correct block means against RAW-supported planes while retaining native texture.

    The CPU RGB extent starts on the sensor's 8-pixel block grid. ROI callers
    supply one surrounding block for interpolation. The RAW covers the full
    visible sensor so plane admission is independent of the requested ROI.
    """
    left, top = origin
    if left % 8 or top % 8:
        raise ValueError("Flat shading requires a Bayer-aligned 8-pixel block extent")
    if shot + read == 0 or min(raw.shape) < 256:
        return 0
    field = _flat_field(raw.to(device), colors, shot, read)
    h, w = rgb.shape[-2:]
    fy, fx = top // 8, left // 8
    field = field[:, :, fy : fy + h // 8 + 1, fx : fx + w // 8 + 1]
    # The blended image normally lives on the host. Transfer the small fitted grid
    # and apply its correction there, avoiding a full RGB round trip through CUDA.
    field = field.to(rgb.device)
    support = field[0, 3].detach().cpu().numpy()
    count = int(np.count_nonzero(support))
    if not count:
        return 0
    mean = F.avg_pool2d(rgb[None], 8, 8)
    mean = F.pad(mean, (0, 1, 0, 1), mode="replicate")
    adjustment = field[:, :3] - mean * field[:, 3:]
    for y in range(0, h, 256):
        stop = min(y + 256, h)
        top_cell = max(0, y // 8 - 1)
        bottom_cell = min((stop + 7) // 8 + 1, adjustment.shape[2])
        columns = np.flatnonzero(support[top_cell:bottom_cell].any(axis=0))
        if not columns.size:
            continue
        # A neighboring zero cell supplies the same bilinear endpoints as the full grid.
        # Use whole 256-pixel blocks so narrow admitted bands keep a vectorizable width.
        grid_width = adjustment.shape[3]
        left_cell = max(0, min((int(columns[0]) - 1) // 32 * 32, grid_width - 32))
        right_cell = min(grid_width, (int(columns[-1]) + 33) // 32 * 32)
        left = 8 * left_cell
        right = min(w, 8 * right_cell)
        stripe = F.interpolate(
            adjustment[:, :, top_cell:bottom_cell, left_cell:right_cell],
            scale_factor=8,
            mode="bilinear",
            align_corners=False,
        )
        first_row = y - 8 * top_cell
        rgb[:, y:stop, left:right].add_(
            stripe[0, :, first_row : first_row + stop - y, : right - left]
        )
    return count


def _smooth_sensor_field(raw, colors, shot, read):
    """Fit affine radiance only where independent Bayer measurements support it."""
    h, w = raw.shape
    # Each grid cell contains sixteen observations of each Bayer phase.
    phases = F.pixel_unshuffle(raw[None, None, : h // 8 * 8, : w // 8 * 8], 2)
    means = F.avg_pool2d(phases, 4)
    # A diagonal Haar difference annihilates a plane, including its slope.
    haar = (
        phases[..., ::2, ::2]
        - phases[..., 1::2, ::2]
        - phases[..., ::2, 1::2]
        + phases[..., 1::2, 1::2]
    ) * 0.5
    local_variance = F.avg_pool2d(haar.square(), 2)
    measured_variance = F.avg_pool2d(local_variance, 5, 1, 2, count_include_pad=False)
    # The local estimate averages 100 squared noise samples. Allow sampling error.
    variance = (1.4 * measured_variance).clamp_min(1e-12)
    # A single bright point, or repeated sub-cell structure common to the two
    # green phases, can disappear in the block means. Keep the neural output there.
    g1, g2 = [i for i, c in enumerate(colors) if c == 1]
    g = phases[:, g1 : g1 + 1]
    other = phases[:, g2 : g2 + 1]
    covariance = F.avg_pool2d(g * other, 4) - means[:, g1 : g1 + 1] * means[:, g2 : g2 + 1]
    coherence = F.avg_pool2d(covariance, 5, 1, 2, count_include_pad=False)
    noise = torch.minimum(variance, shot * means.clamp_min(0) + read).clamp_min(1e-12)
    green_noise = (noise[:, g1 : g1 + 1] + noise[:, g2 : g2 + 1]) / 2
    peaks = torch.maximum(F.max_pool2d(phases, 4) - means, means + F.max_pool2d(-phases, 4))
    protected = coherence.abs() > 0.22 * green_noise
    # Faint extended contours can be individually insignificant in a small
    # window. Independent greens should trace the same contour across cells.
    # Remove a local plane's DC and slope with a centered symmetric filter.
    greens = means[:, [g1, g2]]
    smooth = F.avg_pool2d(greens, 7, 1, 3, count_include_pad=False)
    band = greens - smooth
    cross = F.avg_pool2d(band[:, :1] * band[:, 1:], 5, 1, 2, count_include_pad=False)
    safe = 1 - F.max_pool2d(protected.float(), 3, 1, 1)
    # A single noisy cell can look coherent by chance. Require agreement in
    # the wider neighbourhood as well, and feather the transition in evidence.
    ratio = cross / (green_noise / 16)
    wider = F.avg_pool2d(ratio, 9, 1, 4, count_include_pad=False)
    contours = ((ratio - 0.35) / 0.6).clamp(0, 1) * ((wider - 0.22) / 0.35).clamp(0, 1)
    contours = F.avg_pool2d(F.max_pool2d(contours, 3, 1, 1), 3, 1, 1, count_include_pad=False)
    del haar, g, other

    field = _fit_field(means, colors, shot, read, 4, variance)
    broad = torch.zeros_like(field[:, 3:])
    for n in (8, 16, 32, 64):
        if n > min(means.shape[-2:]):
            break
        larger = _fit_field(means, colors, shot, read, n, variance)
        if n >= 16:
            broad = torch.maximum(broad, larger[:, 3:])
        field = larger + field * (1 - larger[:, 3:])
    # Where a nearby edge rejects some windows, trust the surviving planes
    # once their combined taper has substantial interior support.
    alpha = field[:, 3:]
    # A few small plane fits can pass by chance within fine mesh. Only extend
    # them near a window with at least 128x128 pixels of consistent evidence.
    broad = F.max_pool2d(broad, (1, 25), 1, (0, 12))
    broad = F.max_pool2d(broad, (25, 1), 1, (12, 0))
    broad = F.avg_pool2d(broad, 5, 1, 2, count_include_pad=False).clamp_max(1)
    field = field * (broad * safe / alpha.clamp_min(0.25))
    # Locate exceptional samples at their actual Bayer sites. Vetoing a whole
    # 8-pixel cell around one light produces small square islands in dark skies.
    candidates = (peaks.square() > 36 * noise) & (F.max_pool2d(field[:, 3:], 3, 1, 1) > 0)
    phase, cy, cx = candidates[0].nonzero(as_tuple=True)
    samples = phases[0].unfold(1, 4, 4).unfold(2, 4, 4)[phase, cy, cx]
    outlier = (samples - means[0, phase, cy, cx, None, None]).square() > 36 * noise[
        0, phase, cy, cx, None, None
    ]
    cell, dy, dx = outlier.nonzero(as_tuple=True)
    points = torch.stack(
        (8 * cy[cell] + 2 * dy + phase[cell] // 2, 8 * cx[cell] + 2 * dx + phase[cell] % 2), 1
    )
    return torch.cat((field * (1 - contours), field[:, 3:] * contours), 1), points.cpu().numpy()


def _contour_bias(rgb, raw, colors, shot, read, device):
    """Estimate only the low-frequency error of the prediction at real CFA sites."""
    h, w = (n // 8 * 8 for n in raw.shape)
    errors = []
    for phase, color in enumerate(colors):
        dy, dx = divmod(phase, 2)
        measured = raw[dy:h:2, dx:w:2]
        prediction = rgb[color, dy:h:2, dx:w:2]
        errors.append(F.avg_pool2d((measured - prediction)[None, None].to(device), 4))
    delta = torch.cat(
        [
            torch.stack([e for e, c in zip(errors, colors) if c == color]).mean(0)
            for color in range(3)
        ],
        1,
    )
    # A 5x5 neighbourhood has 400 samples per physical phase. Bound the
    # influence of bright edges and soft-threshold small offsets at one SEM.
    signal = F.avg_pool2d(raw[None, None, :h, :w].to(device), 8)
    sigma = (signal.clamp_min(0) * shot + read + 1e-12).sqrt()
    dc = F.avg_pool2d(delta.clamp(-2 * sigma, 2 * sigma), 5, 1, 2, count_include_pad=False)
    dc = dc.sign() * (dc.abs() - sigma / 20).clamp_min(0)
    return F.pad(dc, (0, 2, 0, 2), mode="replicate")


def _protect_points(stripe, points, top, left):
    """Taper restoration over four native pixels around each exceptional sample."""
    _, h, w = stripe.shape
    y, x = points.T
    take = (y >= top - 4) & (y < top + h + 4) & (x >= left - 4) & (x < left + w + 4)
    if not take.any():
        return
    dy, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    distance = np.hypot(dy, dx)
    keep = distance < 4
    yy = y[take, None] - top + dy[keep]
    xx = x[take, None] - left + dx[keep]
    inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    indices, inverse = np.unique((yy * w + xx)[inside], return_inverse=True)
    # Overlapping point-spread functions use the nearest point's taper.
    weight = np.ones(len(indices), dtype="float32")
    tapers = np.sin(distance[keep] * (np.pi / 8)) ** 2
    np.minimum.at(weight, inverse, np.broadcast_to(tapers, yy.shape)[inside])
    stripe[:, indices // w, indices % w] *= torch.as_tensor(weight, device=stripe.device)


def restore_smooth_regions(rgb, raw, colors, shot, read, *, origin, device):
    """Replace unsupported texture and tile offsets with a sensor-anchored surface.

    The RGB extent starts on the 8-pixel sensor grid. Each surface is stored as
    premultiplied RGB and coverage. Interpolating both preserves soft boundaries.
    """
    if min(raw.shape) < 128 or shot + read == 0:
        return 0
    left, top = origin
    if left % 8 or top % 8:
        raise ValueError("Smooth-region restoration needs an 8-pixel-aligned extent")
    h, w = rgb.shape[-2:]
    # Only windows touching the output matter. Preserve the global largest
    # window stride and all its neighbours when evaluating a small sensor ROI.
    stride, halo = 256, 768
    x0 = max(0, (left - halo) // stride * stride)
    y0 = max(0, (top - halo) // stride * stride)
    x1 = min(raw.shape[1], ((left + w + halo + stride - 1) // stride) * stride)
    y1 = min(raw.shape[0], ((top + h + halo + stride - 1) // stride) * stride)
    field, points = _smooth_sensor_field(raw[y0:y1, x0:x1].to(device), colors, shot, read)
    points += np.array([y0 - top, x0 - left])
    fy, fx = (top - y0) // 8, (left - x0) // 8
    field = F.pad(field, (0, 2, 0, 2), mode="replicate")
    field = field[:, :, fy : fy + (h + 7) // 8 + 1, fx : fx + (w + 7) // 8 + 1]
    support = (field[0, 3] + field[0, 4]).detach().cpu().numpy()
    count = int(np.count_nonzero(support))
    if not count:
        return 0
    if min(h, w) >= 8:
        dc = _contour_bias(rgb, raw[top : top + h, left : left + w], colors, shot, read, device)
        field[:, :3] += field[:, 4:] * dc[:, :, : field.shape[2], : field.shape[3]]
    field = field[:, :4]
    for y in range(0, h, 256):
        stop = min(y + 256, h)
        first = max(0, y // 8 - 1)
        last = min(field.shape[2], (stop + 7) // 8 + 1)
        live = np.flatnonzero(support[first:last].any(axis=0))
        if not live.size:
            continue
        a = max(0, int(live[0]) - 1)
        b = min(field.shape[3], int(live[-1]) + 2)
        start_x, stop_x = a * 8, min(w, b * 8)
        if start_x >= stop_x:
            continue
        stripe = F.interpolate(
            field[:, :, first:last, a:b], scale_factor=8, mode="bilinear", align_corners=False
        )[0]
        i = y - first * 8
        stripe = stripe[:, i : i + stop - y, : stop_x - start_x]
        _protect_points(stripe, points, y, start_x)
        patch = rgb[:, y:stop, start_x:stop_x]
        result = patch.to(device) * (1 - stripe[3:]) + stripe[:3]
        patch.copy_(result)
    return count
