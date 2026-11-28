"""Use uncensored ADC-only Bayer samples to correct a camera-linear prediction."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def apply_adc_detail(rgb, raw, colors, wb):
    """Correct a CPU CHW float32 frame in place, after blending all tiles."""
    gains = np.asarray((1, 1, 1) if wb is None else wb, dtype=np.float32).reshape(3)
    if not (np.isfinite(gains) & (gains > 0)).all():
        raise ValueError("ADC detail needs finite positive white balance gains")
    pattern = np.asarray(colors).reshape(4)
    if sorted(pattern.tolist()) != [0, 1, 1, 2]:
        raise ValueError("ADC detail needs one RGB Bayer pattern per frame")

    def correct_rows(bounds):
        first, last = bounds
        _transfer_residual(rgb, raw, pattern, gains, first, last)
        _restore_constant_cells(rgb, raw, pattern, first, last)

    if raw.size < 4_000_000:
        correct_rows((0, raw.shape[0]))
    else:
        # Workers share the read-only mosaic. Disjoint even row spans preserve
        # phase and allow the constant-cell check to see across worker boundaries.
        bounds = [(y, min(y + 512, raw.shape[0])) for y in range(0, raw.shape[0], 512)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(correct_rows, bounds))


def _transfer_residual(rgb, raw, pattern, gains, first, last):
    # Even row strips retain sensor phase and bound scratch space on large frames.
    for start in range(first, last, 128):
        for phase, measured in enumerate(pattern):
            region = np.s_[start + phase // 2 : start + 128 : 2, phase % 2 :: 2]
            sample = raw[region]
            observed = rgb[measured][region]
            valid = (sample > 1 / 65535) & (sample < 1 - 1 / 65535)
            residual = sample - observed
            denom = np.maximum(observed * gains[measured], 0) + 0.025
            for channel in range(3):
                if channel == measured:
                    continue
                target = rgb[channel][region]
                ratio = (np.maximum(target * gains[channel], 0) + 0.025) / denom
                slope = ratio.clip(0.125, 8) * (gains[measured] / gains[channel])
                np.add(target, residual * slope, out=target, where=valid)
            np.copyto(observed, sample, where=valid)


def _restore_constant_cells(rgb, raw, pattern, first, last):
    # Nine identical, entirely uncensored Bayer cells and two matching greens
    # directly supply a constant RGB estimate. Require the full sensor halo.
    height, width = raw.shape[0] // 2, raw.shape[1] // 2
    if min(height, width) < 3:
        return
    planes = [raw[y : 2 * height : 2, x : 2 * width : 2] for y, x in np.ndindex(2, 2)]
    green_a, green_b = np.flatnonzero(pattern == 1)
    end = min(last // 2, height - 1)
    for start in range(max(first // 2, 1), end, 64):
        stop = min(start + 64, end)
        center = np.s_[start:stop, 1:-1]
        flat = planes[green_a][center] == planes[green_b][center]
        for plane in planes:
            value = plane[center]
            flat &= (value > 1 / 65535) & (value < 1 - 1 / 65535)
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                flat &= value == plane[start + dy : stop + dy, 1 + dx : width - 1 + dx]
            if not flat.any():
                break
        if flat.any():
            for channel in range(3):
                sample = planes[np.flatnonzero(pattern == channel)[0]][center]
                for y, x in np.ndindex(2, 2):
                    target = rgb[
                        channel, 2 * start + y : 2 * stop + y : 2, 2 + x : 2 * (width - 1) + x : 2
                    ]
                    np.copyto(target, sample, where=flat)
