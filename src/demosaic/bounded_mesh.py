"""Find a bounded set of sub-noise repeating wire patches on the native sensor grid."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .cfa import PATTERNS
from .inference import restore_tiled, validate_sensor_roi

CELL = 160
MAX_SEEDS = 128
MAX_DELIVERED = 32


def _scores(raw, colors, shot, read):
    from scipy.fft import rfft2

    half = CELL // 2
    ny, nx = (n // CELL for n in raw.shape)
    a, b = np.flatnonzero(np.asarray(colors) == 1)
    window = np.outer(np.hanning(half), np.hanning(half)).astype(np.float32)
    mass = window.sum()
    energy = np.square(window).sum()
    fy = np.fft.fftfreq(half, d=2)[:, None]
    fx = np.fft.rfftfreq(half, d=2)
    radius = np.hypot(fy, fx)
    band = (radius >= 0.077) & (radius <= 0.195) & (abs(fy) > 0.26 * fx) & (abs(fy) < 3.8 * fx)
    bins = np.concatenate([np.flatnonzero(band & side) for side in (fy > 0, fy < 0)])
    power = np.empty((ny, nx, len(bins)), np.float32)
    variance = np.empty((ny, nx), np.float32)
    # Batch the FFTs by sensor rows. Only the diagonal spectral bands survive each batch.
    for y in range(0, ny, 4):
        stop = min(y + 4, ny)
        strip = raw[y * CELL : stop * CELL, : nx * CELL]
        luminance = (strip[a // 2 :: 2, a % 2 :: 2] + strip[b // 2 :: 2, b % 2 :: 2]) * 0.5
        cells = luminance.reshape(stop - y, half, nx, half).transpose(0, 2, 1, 3)
        weighted = cells * window
        wave = rfft2(weighted - weighted.sum((-2, -1), keepdims=True) / mass * window, workers=4)
        diagonal = wave.reshape(stop - y, nx, -1)[:, :, bins]
        band_power = np.square(diagonal.real) + np.square(diagonal.imag)
        var = 0.5 * (np.maximum(cells.mean((-2, -1)), 0) * shot + read)
        variance[y:stop] = var
        mid = (len(bins) - 1) // 2
        median = np.partition(band_power, mid, axis=-1)[:, :, mid]
        noise = np.maximum(var * energy, median / np.float32(np.log(2)))
        power[y:stop] = band_power / np.maximum(noise[:, :, None], 1e-10)

    # Rank each direction at the frequency recurring in the four neighboring cells.
    log_power = np.log1p(power)
    total = np.zeros_like(log_power)
    total[:-1] += log_power[1:]
    total[1:] += log_power[:-1]
    total[:, :-1] += log_power[:, 1:]
    total[:, 1:] += log_power[:, :-1]
    count = np.full((ny, nx), 4, np.float32)
    count[[0, -1]] -= 1
    count[:, [0, -1]] -= 1
    recurring = np.expm1(total / count[:, :, None])
    scores, amplitudes = [], []
    for donors, local in zip(np.split(recurring, 2, -1), np.split(power, 2, -1), strict=True):
        strongest = donors.argmax(-1)[:, :, None]
        recurrence = np.take_along_axis(donors, strongest, axis=2)[:, :, 0]
        measured = np.take_along_axis(local, strongest, axis=2)[:, :, 0]
        scores.append(np.sqrt(recurrence * measured))
        amplitude = 2 * np.sqrt(variance * energy * measured) / mass
        amplitudes.append(amplitude / np.sqrt(np.maximum(variance, 1e-12)))
    eligible = (np.maximum(*amplitudes) < 0.48) & (np.minimum(*amplitudes) > 0.025)
    return np.where(eligible, np.minimum(*scores), 0)


def _packed_window(raw, x, y, side):
    region = raw[y : y + side, x : x + side]
    return np.stack([region[i::2, j::2] for i in (0, 1) for j in (0, 1)])


def _propose(raw, colors, shot, read):
    from .mesh_carrier_fit import _spacing

    scores = _scores(raw, colors, shot, read)
    yy, xx = np.indices(scores.shape)
    h, w = raw.shape
    # Keep all four 128-pixel frequency donors inside the actual visible mosaic.
    valid = (xx > 0) & (yy > 0) & ((xx + 1) * CELL + 128 <= w) & ((yy + 1) * CELL + 128 <= h)
    scores[~valid] = 0
    order = np.argsort(-scores.ravel(), kind="stable")[:MAX_SEEDS]
    seeds = [divmod(int(n), scores.shape[1]) for n in order if scores.flat[n] >= 2.5]

    def has_pair(cell):
        iy, ix = cell
        window = _packed_window(raw, ix * CELL - 128, iy * CELL - 128, CELL + 256)
        return _spacing(window, colors, 128, 128) is not None

    with ThreadPoolExecutor(max_workers=4) as pool:
        kept = [cell for cell, ok in zip(seeds, pool.map(has_pair, seeds), strict=True) if ok]
        nearby = {
            (y, x)
            for iy, ix in kept
            for y in range(iy - 1, iy + 2)
            for x in range(ix - 1, ix + 2)
            if 0 <= y < scores.shape[0] and 0 <= x < scores.shape[1] and scores[y, x] >= 1.5
        }
        neighbors = sorted(nearby.difference(seeds), key=lambda cell: (-scores[cell], cell))[
            :MAX_SEEDS
        ]
        kept.extend(
            cell for cell, ok in zip(neighbors, pool.map(has_pair, neighbors), strict=True) if ok
        )
    return [(x * CELL, y * CELL) for y, x in kept[:MAX_DELIVERED]], len(seeds) + len(neighbors)


def _host_array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def restore_with_mesh(model, raw, colors, *, shot, read, wb=None, matrix=None, roi=None, **options):
    """Restore native tiles and refine only sensor-aligned cells with exterior RAW support."""
    start = time.perf_counter()
    array = _host_array(raw).astype(np.float32, copy=False)
    h, w = array.shape
    x, y, width, height = validate_sensor_roi(roi, array.shape) if roi is not None else (0, 0, w, h)
    color_ids = tuple(_host_array(colors).tolist())
    if color_ids not in PATTERNS.values():
        raise ValueError("Mesh recovery requires the four color indices of a Bayer CFA")
    gains = np.ones(3) if wb is None else _host_array(wb).reshape(3)
    transform = np.eye(3) if matrix is None else _host_array(matrix).reshape(3, 3)
    left, top = x // CELL * CELL, y // CELL * CELL
    right = min(w, (x + width + CELL - 1) // CELL * CELL)
    bottom = min(h, (y + height + CELL - 1) // CELL * CELL)
    extent = None if roi is None else (left, top, right - left, bottom - top)
    with ThreadPoolExecutor(max_workers=1) as worker:
        # The proposal uses only observed RAW. Its CPU FFTs can run during the native neural pass.
        pending = None
        if shot + read > 0 and min(h, w) >= 2 * CELL + 128:
            pending = worker.submit(_propose, array, color_ids, shot, read)
        parent, stats = restore_tiled(
            model, raw, colors, shot=shot, read=read, wb=wb, matrix=matrix, roi=extent, **options
        )
        cells, tested = pending.result() if pending is not None else ([], 0)

    selected = [
        (a, b)
        for a, b in cells
        if a < x + width and b < y + height and a + CELL > x and b + CELL > y
    ]
    frame = parent.numpy()

    def refine(cell):
        from .mesh_carrier_fit import refine_raw_mesh_carriers
        from .scene_carrier import FIELD, refine_scene_carriers

        a, b = cell
        # The local fit and its four donors use a common even origin at every sensor edge.
        window = _packed_window(array, a - 128, b - 128, CELL + 256)
        tile = frame[:, b - top : b - top + CELL, a - left : a - left + CELL]
        fitted = refine_raw_mesh_carriers(
            tile,
            window,
            color_ids,
            (128, 128, CELL, CELL),
            shot=shot,
            read=read,
            white_balance=gains,
            camera_to_srgb=transform,
        )
        if min(h, w) >= FIELD:
            lx = min(max(a - (FIELD - CELL) // 2, 0), w // 2 * 2 - FIELD)
            ly = min(max(b - (FIELD - CELL) // 2, 0), h // 2 * 2 - FIELD)
            exterior = _packed_window(array, lx, ly, FIELD)
            fitted, _ = refine_scene_carriers(
                fitted,
                exterior,
                color_ids,
                a - lx,
                b - ly,
                shot,
                read,
                gains,
                transform,
                short_guard=True,
            )
        if fitted is tile:
            return False
        tile[:] = fitted
        return True

    with ThreadPoolExecutor(max_workers=4) as workers:
        changed = sum(workers.map(refine, selected))
    stats["bounded_mesh"] = {
        "tested_on_full_frame": tested,
        "selected_on_full_frame": len(cells),
        "maximum_selected": MAX_DELIVERED,
        "changed_in_extent": changed,
    }
    if roi is not None:
        stats["sensor_roi"]["xywh"] = [x, y, width, height]
        stats["sensor_roi"]["mesh_context_xywh"] = list(extent)
    stats["seconds"] = time.perf_counter() - start
    return parent[:, y - top : y - top + height, x - left : x - left + width], stats
