"""FP32 measurement projection for the full-resolution, physically anchored RGB trunk."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(
    condition,
    weights,
    bias,
    result,
    height: tl.constexpr,
    width: tl.constexpr,
    batch_stride: tl.constexpr,
    channel_stride: tl.constexpr,
    row_stride: tl.constexpr,
    column_stride: tl.constexpr,
    block: tl.constexpr,
):
    pixels = tl.program_id(0) * block + tl.arange(0, block)
    batch = tl.program_id(1)
    channels = tl.arange(0, 64)
    valid = pixels < height * width
    offsets = pixels // width * row_stride + pixels % width * column_stride
    source = condition + batch * batch_stride
    red = tl.load(source + 3 * channel_stride + offsets, valid, 0) > 0
    blue = tl.load(source + 5 * channel_stride + offsets, valid, 0) > 0
    color = tl.where(red, 0, tl.where(blue, 2, 1))
    measured = tl.load(source + color * channel_stride + offsets, valid, 0)

    # Each pixel has one observed channel and one matching unit CFA mask.
    columns = weights + channels * 21
    signal_weight = tl.load(columns[None, :] + color[:, None])
    mask_weight = tl.load(columns[None, :] + 3 + color[:, None])
    # The dense FP32 projection rounds the measurement product before adding
    # the mask. Fusing these two operations can change a downstream FP16 tile.
    accum = measured[:, None] * signal_weight + mask_weight
    # Photometric anchors, WB and camera matrix are constant across each tile.
    # Keep the dense convolution's order and add the bias last.
    for channel in tl.static_range(6, 21):
        value = tl.load(source + channel * channel_stride)
        weight = tl.load(columns + channel)
        accum = tl.fma(value, weight[None, :], accum)
    accum += tl.load(bias + channels)[None, :]
    destination = result + ((batch * height * width + pixels[:, None]) * 64 + channels[None, :])
    tl.store(destination, accum, valid[:, None])


def project_measurements(adapter, condition):
    """Project the anchored 21-channel condition into the native NHWC head."""
    batch, _, height, width = condition.shape
    result = torch.empty(
        (batch, 64, height, width),
        dtype=torch.float32,
        device=condition.device,
        memory_format=torch.channels_last,
    )
    block = 32
    with torch.cuda.device(condition.device):
        _project[(triton.cdiv(height * width, block), batch)](
            condition,
            adapter.weight,
            adapter.bias,
            result,
            height,
            width,
            *condition.stride(),
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return result
