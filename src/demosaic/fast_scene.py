"""Allocate neural inference by local Bayer detail, then restore the native sensor grid."""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

# Independent separable 3/4, 1/4 weights scale the local shot and read variance.
BIN_VARIANCE_FACTOR = (0.75**2 + 0.25**2) ** 2


def bin_bayer(raw):
    """Bin each CFA phase at the physical center of the corresponding 2x sensor pixel."""
    h, w = raw.shape
    if min(h, w) < 2:
        raise ValueError("A Bayer frame needs all four physical phases")
    for axis, length in [(0, h), (1, w)]:
        extra = -length % 4
        if extra:
            i = torch.arange(length, length + extra, device=raw.device)
            raw = torch.cat((raw, raw.index_select(axis, _phase_indices(i, length))), axis)
    cells = raw.reshape(raw.shape[0] // 4, 2, 2, raw.shape[1] // 4, 2, 2)
    weights = raw.new_tensor([[0.75, 0.25], [0.25, 0.75]])
    return torch.einsum("yapxbq,ap,bq->ypxq", cells, weights, weights).reshape(
        raw.shape[0] // 2, raw.shape[1] // 2
    )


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


def _fit_field(blocks, colors, shot, read, n):
    step = n // 2
    patches = blocks.unfold(2, n, step).unfold(3, n, step)
    z = torch.arange(n, device=blocks.device, dtype=blocks.dtype) - (n - 1) / 2
    center = patches.mean((-1, -2), keepdim=True)
    dx = (patches * z).mean((-1, -2), keepdim=True) / z.square().mean()
    dy = (patches * z[:, None]).mean((-1, -2), keepdim=True) / z.square().mean()
    fit = center + dx * z + dy * z[:, None]
    residual = patches - fit
    var = (shot * fit.clamp_min(0) + read + 1.0e-12) / 16
    valid = (fit.amin((-1, -2)) >= 0) & (fit.amax((-1, -2)) < 0.9)
    # Reject excess total or localized residual energy at three block sizes.
    for k in (1, 2, 4):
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


def _blend_flat_field(raw, base, colors, shot, read):
    """Blend accepted planes into the neural base one 512-row strip at a time."""
    h, w = raw.shape
    field = _flat_field(raw, colors, shot, read)
    if field is not None:
        # Block-grid plane and confidence are interpolated together before blending.
        for y in range(0, h, 512):
            start = max(0, y // 8 - 1)
            end = min((min(y + 512, h) + 7) // 8 + 1, field.shape[-2])
            values = F.interpolate(
                field[:, :, start:end], scale_factor=8, mode="bilinear", align_corners=False
            )[0, :, y - 8 * start : min(y + 512, h) - 8 * start, :w]
            patch = base[:, y : y + 512]
            patch.mul_(1 - values[3:]).add_(values[:3])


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


def _luminance_detail(error, taper, noise_energy, band, diagonal):
    """Shrink the spectrum of the noise-normalized Bayer residual and overlap-add."""
    p = taper.size(0)
    stride = p // 2
    win = error.unfold(0, p, stride).unfold(1, p, stride) * taper
    spectrum = torch.fft.rfft2(win)
    power = spectrum.abs().square() / noise_energy
    energy = win.square().sum((-1, -2), keepdim=True) / noise_energy
    threshold = 11 - 7 * ((energy - 1.1) / 0.8).clamp(0, 1)
    threshold = torch.where(diagonal, threshold.clamp_max(5.0), threshold)
    gain = (1 - threshold / power.clamp_min(1e-8)).clamp_min(0) * band
    refined = torch.fft.irfft2(spectrum * gain, s=(p, p)) * taper
    columns = refined.permute(2, 3, 0, 1).reshape(1, p * p, -1)
    detail = F.fold(columns, error.shape, p, stride=stride)[0, 0]
    return detail


def _chromatic_detail(error, detail, colors):
    """Recover local channel differences in regions with residual power above the noise floor."""
    # Restore residual channel differences from neighboring measurements on each CFA phase.
    phases_res = F.pixel_unshuffle((error - detail)[None, None], 2)
    mean = F.avg_pool2d(phases_res, 3, 1, 1)
    energy = F.avg_pool2d(mean.square(), 5, 1, 2)
    chroma = mean * (1 - (0.17 / energy.clamp_min(1e-8))).clamp_min(0)
    rgb_chroma = torch.stack(
        [
            chroma[0, [i for i, c in enumerate(colors) if c == channel]].mean(0)
            for channel in range(3)
        ]
    )
    correction = F.interpolate(
        rgb_chroma[None], scale_factor=2, mode="bilinear", align_corners=False
    )[0]
    local_power = F.avg_pool2d(error[None, None].square(), 16, 8, padding=4)
    support = F.interpolate(
        ((local_power - 1.45) / 0.9).clamp(0, 1),
        size=detail.shape,
        mode="bilinear",
        align_corners=False,
    )[0]
    return support * correction


def _native_reconstruction(raw, base, colors, shot, read):
    """Filter the observed residual in overlapping native windows with unit noise variance."""
    h, w = raw.shape
    device = raw.device
    p, stride = 128, 64
    hp, wp = ((h + stride - 1) // stride) * stride, ((w + stride - 1) // stride) * stride
    xs = _phase_indices(torch.arange(-stride, wp + stride, device=device), w)
    _blend_flat_field(raw, base, colors, shot, read)
    color_table = torch.tensor(colors, device=device, dtype=torch.int64)
    taper = (torch.pi * (torch.arange(p, device=device) + 0.5) / p).sin()
    taper = taper[:, None] * taper
    noise_energy = taper.square().sum()
    fy = torch.fft.fftfreq(p, device=device)[:, None].abs()
    fx = torch.fft.rfftfreq(p, device=device)
    # Reject energy near the CFA chroma replicas. The base supplies their color information.
    band = (
        ((0.60 - fx - fy) * 12).clamp(0, 1)
        * ((0.49 - fx) * 24).clamp(0, 1)
        * ((0.49 - fy) * 24).clamp(0, 1)
    )
    radius = (fx.square() + fy.square()).sqrt()
    diagonal = (radius > 0.06) & (radius < 0.24) & (fx > 0.18 * fy) & (fy > 0.18 * fx)
    result = torch.empty((3, h, w), dtype=torch.float32)
    for y in range(0, hp, 512):
        stop = min(y + 512, hp)
        ys = _phase_indices(torch.arange(y - stride, stop + stride, device=device), h)
        b = base.index_select(1, ys).index_select(2, xs)
        obs = raw.index_select(0, ys).index_select(1, xs)
        phases = 2 * (ys % 2)[:, None] + (xs % 2)
        prediction = b.gather(0, color_table[phases][None])[0]
        sigma = (shot * prediction.clamp_min(0) + max(read, 1e-10)).sqrt()
        error = (obs - prediction) / sigma
        local_amp = F.avg_pool2d(error.abs()[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
        bound = 5 + 2.5 * local_amp
        error = error.clamp(-bound, bound)
        detail = _luminance_detail(error, taper, noise_energy, band, diagonal)
        detail = (detail + _chromatic_detail(error, detail, colors))[
            :, stride : stride + min(stop, h) - y, stride : stride + w
        ]
        patch = base[:, y : min(stop, h)]
        result[:, y : min(stop, h)].copy_(
            patch + detail * (shot * patch.clamp_min(0) + max(read, 1e-10)).sqrt()
        )
    return result


def _phase_indices(i, length):
    """Extend a sensor axis with the nearest available sample of the same parity."""
    return torch.where(i < 0, i % 2, torch.where(i >= length, length - 1 - (length - 1 - i) % 2, i))


def _priorities(raw, colors, shot, read, core, rows, cols):
    h, w = raw.shape
    greens = [i for i, c in enumerate(colors) if c == 1]
    g = (
        raw[greens[0] // 2 : h // 2 * 2 : 2, greens[0] % 2 : w // 2 * 2 : 2]
        + raw[greens[1] // 2 : h // 2 * 2 : 2, greens[1] % 2 : w // 2 * 2 : 2]
    ) * 0.5
    g = F.avg_pool2d(g[None, None], 2, 2, ceil_mode=True)
    band = g - F.avg_pool2d(g, 5, 1, 2, count_include_pad=False)
    power = torch.log1p(band.square() / (shot * g.clamp_min(0) + max(read, 1.0e-10)))
    side = core // 4
    power = F.pad(
        power,
        (0, cols * side - power.shape[-1], 0, rows * side - power.shape[-2]),
        mode="replicate",
    )
    return F.avg_pool2d(power, side, side).flatten()


def adaptive_neural(model, raw, colors, shot, read, options):
    """Group equal-scale Bayer regions into fixed-shape network inputs and blend their cores."""
    from .inference import restore_tiled

    tile = options["tile"]
    # A 1152-pixel engine fits 2x2 native, 4x4 half-scale, or 8x8 quarter-scale regions.
    layout = 2 if tile % 64 == 0 and tile >= 768 else 1
    stamp = tile // layout
    halo = min(stamp // 4, (options["overlap"] + 15) // 16 * 8)
    halo = halo // 8 * 8
    core = stamp - 2 * halo
    fade = min(16, halo // 2)
    h, w = raw.shape
    device = raw.device
    rows = (h + core - 1) // core
    cols = (w + core - 1) // core
    n = rows * cols
    scores = _priorities(raw, colors.tolist(), shot, read, core, rows, cols)
    rank = torch.argsort(scores, descending=True, stable=True)
    scales = torch.full((n,), 4, device=device, dtype=torch.long)
    # Cap work on dense frames; quiet regions can use a coarser scale even below the cap.
    medium = rank[: int(n * 0.44 + 0.5)]
    fine = rank[: max(1, int(n * 0.135 + 0.5))]
    scales[medium[scores[medium] > 0.14]] = 2
    scales[fine[scores[fine] > 0.30]] = 1
    side = core + 2 * fade
    patches = torch.empty(n, 3, side, side, device=device)
    half = bin_bayer(raw)
    levels = (raw, half, bin_bayer(half))
    groups = {}
    neural = 0
    for level, source in enumerate(levels):
        scale = 2**level
        chosen = (scales == scale).nonzero().flatten()
        if not len(chosen):
            continue
        dim = stamp // scale
        per = layout * scale
        count = (len(chosen) + per**2 - 1) // per**2
        # Repeat the last region only to fill the fixed engine shape; discard its duplicate outputs.
        ids = chosen[torch.arange(count * per**2, device=device).clamp_max(len(chosen) - 1)]
        offs = torch.arange(dim, device=device)
        yy = _phase_indices(((ids // cols * core - halo) // scale)[:, None] + offs, source.shape[0])
        xx = _phase_indices(((ids % cols * core - halo) // scale)[:, None] + offs, source.shape[1])
        values = source[yy[:, :, None], xx[:, None, :]]
        atlas = (
            values.reshape(count, per, per, dim, dim).permute(0, 1, 3, 2, 4).reshape(-1, tile).cpu()
        )
        # Post-blend sensor edits run once on the original, full-resolution RAW.
        kw = {
            **options,
            "overlap": 0,
            "adc_detail": False,
            "partial_clipping": False,
            "neutral_highlights": False,
        }
        out, stats = restore_tiled(
            model,
            atlas,
            colors,
            shot=shot * BIN_VARIANCE_FACTOR**level,
            read=read * BIN_VARIANCE_FACTOR**level,
            **kw,
        )
        groups[scale] = {
            "regions": len(chosen),
            "tiles": count,
            "shot": shot * BIN_VARIANCE_FACTOR**level,
            "read": read * BIN_VARIANCE_FACTOR**level,
            "inference": stats,
        }
        neural += stats["seconds"]
        outputs = (
            out.reshape(3, count, per, dim, per, dim)
            .permute(1, 2, 4, 0, 3, 5)
            .reshape(-1, 3, dim, dim)
        )
        for i in range(0, len(chosen), 64):
            pred = outputs[i : min(i + 64, len(chosen))].to(device)
            if scale != 1:
                pred = F.interpolate(pred, scale_factor=scale, mode="bilinear", align_corners=False)
            patches[chosen[i : i + 64]] = pred[
                :, :, halo - fade : halo + core + fade, halo - fade : halo + core + fade
            ]
    # Separable complementary ramps blend adjacent predictions at their native coordinates.
    x = torch.arange(side, device=device)
    edge = (
        (torch.minimum(x, side - 1 - x) + 0.5).div(2 * fade).clamp_max(1)
        if fade
        else torch.ones_like(x, dtype=raw.dtype)
    )
    weight = edge[:, None] * edge
    shape = (rows * core + 2 * fade, cols * core + 2 * fade)

    def blend(vals):
        columns = vals.reshape(n, -1).T[None]
        return F.fold(columns, shape, side, stride=core)[0, :, fade : fade + h, fade : fade + w]

    mass = blend(weight.expand(n, -1, -1))
    base = blend(patches.mul_(weight)) / mass
    return base, {
        "groups": groups,
        "neural_seconds": neural,
        "core": core,
        "halo": halo,
        "blend_width": 2 * fade,
    }


@torch.inference_mode()
def restore_fast_scene(model, raw, colors, *, shot, read, roi=None, **options):
    from .inference import _apply_sensor_edits, validate_sensor_roi

    start = time.perf_counter()
    source = torch.as_tensor(raw, dtype=torch.float32).detach().cpu()
    if source.ndim != 2 or min(source.shape) < 2 or not np.isfinite(source.numpy()).all():
        raise ValueError("Raw must be a finite H×W normalized mosaic")
    if not all(math.isfinite(value) and value >= 0 for value in (shot, read)):
        raise ValueError("Shot and read noise must be finite and nonnegative")
    colors = torch.as_tensor(colors, dtype=torch.long, device="cpu").reshape(-1)
    if sorted(colors.tolist()) != [0, 1, 1, 2]:
        raise ValueError("Expected four Bayer phases")
    tile, overlap = options["tile"], options["overlap"]
    if tile < 32 or tile % 16 or not 0 <= overlap < tile or overlap % 2:
        raise ValueError("Tile must be >=32 and divisible by 16; overlap must be even and <tile")
    if roi is not None:
        roi = validate_sensor_roi(roi, source.shape)
    native = source.to(options["device"])
    base, policy = adaptive_neural(model, native, colors, shot, read, options)
    boundary = time.perf_counter()
    rgb = _native_reconstruction(native, base, colors.tolist(), shot, read)
    policy["native_seconds"] = time.perf_counter() - boundary
    height, width = source.shape
    # Partial clipping consumes complete Bayer cells, including at odd camera edges.
    if options.get("partial_clipping") and (height % 2 or width % 2):
        rows = _phase_indices(torch.arange(height + height % 2), height)
        cols = _phase_indices(torch.arange(width + width % 2), width)
        source = source.index_select(0, rows).index_select(1, cols)
        rgb = rgb.index_select(1, rows).index_select(2, cols)
    stats = _apply_sensor_edits(
        rgb,
        source,
        colors,
        (height, width),
        shot=shot,
        read=read,
        device=options["device"],
        wb=options.get("wb"),
        matrix=options.get("matrix"),
        apply_detail=bool(options.get("adc_detail") and shot == read == 0),
        partial_clipping=options.get("partial_clipping"),
        neutral_highlights=options.get("neutral_highlights"),
    )
    tiles = sum(group["tiles"] for group in policy["groups"].values())
    stats.update(
        seconds=time.perf_counter() - start,
        fast_scene_detail=policy,
        megapixels=height * width / 1e6,
        processed_megapixels=tiles * tile**2 / 1e6,
        tiles=tiles,
        tile=tile,
        overlap=overlap,
        batch_size=options["batch_size"],
        compute_precision=next(iter(policy["groups"].values()))["inference"]["compute_precision"],
    )
    rgb = rgb[:, :height, :width]
    if roi is not None:
        x, y, w, h = roi
        rgb = rgb[:, y : y + h, x : x + w]
        stats["sensor_roi"] = {"xywh": list(roi), "full_grid_tiles": tiles}
    return rgb, stats
