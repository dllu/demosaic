"""Overlap-add the four Fourier windows touching each native Bayer site."""

import torch
import triton
import triton.language as tl


@triton.jit
def _overlap_add(tiles, window, output, lookup, height: tl.constexpr, width: tl.constexpr,
                 ny: tl.constexpr, nx: tl.constexpr, side: tl.constexpr, block: tl.constexpr,
                 indexed: tl.constexpr):
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    plane = tl.program_id(1)
    batch = plane // 9 if indexed else plane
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
            cell = (batch * ny + top + dy) * nx + left + dx
            present = valid
            if indexed:
                # Three orientations, each with a measured, sharpened and validation field.
                entry = tl.load(lookup + cell * 3 + (plane // 3) % 3, mask=valid, other=-1)
                present = valid & (entry >= 0)
                cell = entry * 3 + plane % 3
            cell = cell * 4 + phase
            at = (y % step + (1 - dy) * step) * side + x % step + (1 - dx) * step
            weight = tl.load(window + at, mask=valid, other=0.0)
            value = tl.load(tiles + cell * side * side + at, mask=present, other=0.0)
            numerator += value * weight
            denominator += weight * weight
    tl.store(output + plane * 4 * height * width + pixel,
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
        tiles.contiguous(), window.contiguous(), output, window, height, width, ny, nx, side, 256, False,
        enable_fp_fusion=False,
    )
    return output


def reconstruct_sectors(carrier, discrepancy, support, sectors, gain, mtf_inverse, phases,
                        window, height, width):
    """Invert only windows with supported frequencies, preserving the full Hann denominator."""
    batch, ny, nx, side, frequencies = carrier.shape
    present = torch.stack(
        [(support & (sectors == arm)).any(dim=(-1, -2)) for arm in range(3)], dim=-1
    )
    indices = torch.nonzero(present.flatten(), as_tuple=True)[0]
    shape = (batch, 3, 3, 1, 2 * height, 2 * width)
    if indices.numel() == 0:
        return carrier.real.new_zeros(shape)

    window_ids = indices // 3
    orientation = sectors == (indices % 3)[:, None, None]
    measured = carrier.reshape(-1, side, frequencies)[window_ids] * orientation
    check = discrepancy.reshape(-1, side, frequencies)[window_ids] * orientation
    spectra = torch.stack((measured, measured * gain * mtf_inverse, check), dim=1)
    tiles = torch.fft.irfft2(spectra[:, :, None] * phases, s=(side, side)).contiguous()
    lookup = torch.full_like(present.flatten(), -1, dtype=torch.int32)
    lookup[indices] = torch.arange(indices.numel(), device=indices.device, dtype=torch.int32)
    output = carrier.real.new_empty(shape)
    _overlap_add[(triton.cdiv(4 * height * width, 256), batch * 9)](
        tiles, window.contiguous(), output, lookup, height, width, ny, nx, side, 256, True,
        enable_fp_fusion=False,
    )
    return output
