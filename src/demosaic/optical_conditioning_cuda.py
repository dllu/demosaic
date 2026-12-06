"""Fused native-feature slope limiter for CUDA inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _axis(left, center, right, coefficient):
    before = center - left
    after = right - center
    bound = tl.where(before * after > 0, 0.5 * tl.minimum(tl.abs(before), tl.abs(after)), 0.0)
    return tl.minimum(tl.maximum(0.5 * coefficient * (before - after), -bound), bound)


@triton.jit
def _limited_head(
    source,
    coefficients,
    destination,
    count,
    height: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    x_stride: tl.constexpr,
    y_stride: tl.constexpr,
    gain_batch: tl.constexpr,
    gain_y: tl.constexpr,
    gain_x: tl.constexpr,
    channels_last: tl.constexpr,
    block: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = offset < count
    batch = offset // (height * width * channels)
    if channels_last:
        position = offset // channels
    else:
        position = offset % (height * width)
    x, y = position % width, (position // width) % height
    center = tl.load(source + offset, valid, 0.0)
    gain = tl.load(coefficients + batch * gain_batch + y * gain_y + x * gain_x, valid, 0.0)
    inside_x = valid & (x >= 2) & (x + 2 < width)
    inside_y = valid & (y >= 2) & (y + 2 < height)
    dx = _axis(
        tl.load(source + offset - 2 * x_stride, inside_x, 0.0),
        center,
        tl.load(source + offset + 2 * x_stride, inside_x, 0.0),
        gain,
    )
    dy = _axis(
        tl.load(source + offset - 2 * y_stride, inside_y, 0.0),
        center,
        tl.load(source + offset + 2 * y_stride, inside_y, 0.0),
        gain,
    )
    tl.store(
        destination + offset,
        center + 0.5 * (tl.where(inside_x, dx, 0.0) + tl.where(inside_y, dy, 0.0)),
        valid,
    )


def limited_head(head, gain):
    output = torch.empty_like(head)
    block = 256
    with torch.cuda.device(head.device):
        _limited_head[(triton.cdiv(head.numel(), block),)](
            head,
            gain,
            output,
            head.numel(),
            *head.shape[-2:],
            head.size(1),
            head.stride(3),
            head.stride(2),
            gain.stride(0),
            gain.stride(2),
            gain.stride(3),
            not head.is_contiguous(),
            block,
            enable_fp_fusion=False,
        )
    return output
