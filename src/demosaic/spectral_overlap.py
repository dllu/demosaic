"""Overlap-add the four Fourier windows touching each native Bayer site."""

import torch
import triton
import triton.language as tl


@triton.jit
def _overlap_add(tiles, window, output, height: tl.constexpr, width: tl.constexpr,
                 ny: tl.constexpr, nx: tl.constexpr, side: tl.constexpr, block: tl.constexpr):
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    batch = tl.program_id(1)
    valid = pixel < 4 * height * width
    row = pixel // (2 * width)
    col = pixel % (2 * width)
    phase = 2 * (row % 2) + col % 2
    step = side // 2
    y, x = row // 2, col // 2
    top, left = y // step, x // step
    numerator = tl.full((block,), 0.0, tl.float32)
    denominator = tl.full((block,), 0.0, tl.float32)
    # The Fourier grid includes one half-window of left/top padding. In
    # the cropped interior each site has precisely four contributors.
    for dy in tl.static_range(2):
        for dx in tl.static_range(2):
            cell = ((batch * ny + top + dy) * nx + left + dx) * 4 + phase
            at = (y % step + (1 - dy) * step) * side + x % step + (1 - dx) * step
            weight = tl.load(window + at, mask=valid, other=0.0)
            value = tl.load(tiles + cell * side * side + at, mask=valid, other=0.0)
            numerator += value * weight
            denominator += weight * weight
    tl.store(output + batch * 4 * height * width + pixel,
             numerator / tl.maximum(denominator, 1e-7), mask=valid)


def reconstruct(tiles, window, height, width):
    batch, ny, nx, phases, side, cols = tiles.shape
    if phases != 4 or cols != side or window.shape != (side, side) or side % 2:
        raise ValueError("Expected four square, half-overlapping Bayer windows")
    step = side // 2
    if ny != triton.cdiv(height, step) + 1 or nx != triton.cdiv(width, step) + 1:
        raise ValueError("Window grid differs from the native Bayer region")
    output = tiles.new_empty(batch, 1, 2 * height, 2 * width)
    _overlap_add[(triton.cdiv(4 * height * width, 256), batch)](
        tiles.contiguous(), window.contiguous(), output, height, width, ny, nx, side, 256,
        enable_fp_fusion=False,
    )
    return output
