"""Reduce colour casts in camera-linear highlights after tile blending."""

import numpy as np


def neutral_highlights(rgb, raw, wb=None, matrix=None):
    """Move jointly saturated white highlights halfway toward their brightest channel.

    RGB is the float32 camera-linear CHW output. The raw Bayer samples and
    display white point determine eligibility. Process complete sensor cells
    in bounded strips, extending the nearest complete cell at an odd edge.
    Return the number of eligible output pixels.
    """
    gains = np.asarray((1, 1, 1) if wb is None else wb, dtype=np.float64).reshape(3)
    matrix = np.asarray(np.eye(3) if matrix is None else matrix, dtype=np.float64).reshape(3, 3)
    if not (np.isfinite(gains) & (gains > 0)).all() or not np.isfinite(matrix).all():
        raise ValueError("Neutral highlights require positive finite gains and a finite matrix")
    camera_to_display = matrix * gains
    try:
        white = np.linalg.solve(camera_to_display, np.ones(3)).astype(np.float32)
    except np.linalg.LinAlgError as e:
        raise ValueError("Neutral highlights require an invertible camera matrix") from e
    if not (np.isfinite(white) & (white > 0)).all():
        raise ValueError("Camera calibration must map display white to positive sensor values")
    camera_to_display = camera_to_display.astype(np.float32)
    height, width = raw.shape
    cell_h, cell_w = height // 2, width // 2

    # Pixel centres lie one quarter cell to either side of a Bayer cell centre.
    def neighbors(pos, count):
        left = (pos - 1) // 2
        fraction = np.where(pos % 2, np.float32(0.25), np.float32(0.75))
        return left.clip(0, count - 1), (left + 1).clip(0, count - 1), fraction

    x0, x1, fx = neighbors(np.arange(width), cell_w)
    eligible = 0
    for first in range(0, height, 128):
        end = min(first + 128, height)
        y0, y1, fy = neighbors(np.arange(first, end), cell_h)
        top, bottom = y0[0], y1[-1] + 1
        block = raw[2 * top : 2 * bottom, : 2 * cell_w]
        cell = np.minimum(block[::2, ::2], block[::2, 1::2])
        np.minimum(cell, block[1::2, ::2], out=cell)
        np.minimum(cell, block[1::2, 1::2], out=cell)
        if cell.max() <= 0.96:
            continue
        alpha = ((cell - 0.96) / (0.995 - 0.96)).clip(0, 1)
        horizontal = alpha[:, x0] * (1 - fx) + alpha[:, x1] * fx
        weight = (
            horizontal[y0 - top] * (1 - fy[:, None]) + horizontal[y1 - top] * fy[:, None]
        ) * 0.5
        y, x = np.nonzero(weight)
        pixels = rgb[:, first + y, x]
        display = np.einsum("ij,jn->in", camera_to_display, pixels)
        # Feather the display-white boundary so RGB rounding cannot toggle a finite edit.
        ramp = ((display.min(axis=0) - 1) / (2 ** (1 / 8) - 1)).clip(0, 1)
        bright = ramp > 0
        y, x = y[bright], x[bright]
        if not y.size:
            continue
        pixels = pixels[:, bright]
        target = white[:, None] * display[:, bright].max(axis=0)
        rgb[:, first + y, x] = pixels + (weight[y, x] * ramp[bright]) * (target - pixels)
        eligible += y.size
    return eligible
