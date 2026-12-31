"""Bounded-memory, phase-preserving, overlapping tiled inference."""

import hashlib
import math
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import batched, groupby
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .cfa import pack
from .precision import COMPUTE_DTYPES, amp_context

HIGHLIGHT_THRESHOLD = 0.98
CLIPPED_CONTEXT_FRACTION = 1 / 16
NATIVE_PREVIEW_CLIP_FRACTION = 0.01
MAX_NEUTRAL_CLIP_RATIO = 2 ** (2 / 3)


def compile_restoration_blocks(model, *, backend="inductor"):
    """Compile packed-isotropic spatial blocks in place for inference.

    Keep physical IEEE FP32 operations, DINO, parameters and state-dict names
    intact. Compilation is lazy and specializes on the actual input layout,
    shape and precision. This internal opt-in does not change model config,
    checkpoint loading, tiled inference defaults or the CLI.
    """
    if model.config.restoration_backbone != "packed-isotropic":
        raise ValueError("Block compilation requires the packed-isotropic backbone")
    if model.training:
        raise ValueError("Set evaluation mode before preparing inference compilation")
    if not isinstance(backend, str) or not backend:
        raise ValueError("Choose a named torch.compile backend")
    previous = getattr(model, "_restoration_compilation_backend", None)
    if previous is not None:
        if previous != backend:
            raise ValueError("Restoration blocks already use a different compilation backend")
        return model
    restoration = model.packed_isotropic
    for block in [restoration.local_blocks, *restoration.groups, restoration.decoder]:
        # Module.compile changes its call implementation, without registering
        # a wrapper that adds _orig_mod prefixes to portable checkpoint keys.
        block.compile(backend=backend, fullgraph=True)
    model._restoration_compilation_backend = backend
    return model


def _apply_sensor_edits(
    accum,
    raw,
    colors,
    valid_shape,
    *,
    shot,
    read,
    device,
    wb,
    matrix,
    apply_detail,
    partial_clipping,
    neutral_highlights,
    clipped_lights=False,
):
    """Apply optional edits on the physical sensor grid after the final RGB blend."""
    valid_h, valid_w = valid_shape
    rgb = accum[:, :valid_h, :valid_w]
    optional_stats = {}
    detail_seconds = 0.0
    if apply_detail:
        from .adc_detail import apply_adc_detail

        detail_started = time.perf_counter()
        gains = None if wb is None else torch.as_tensor(wb).detach().cpu().numpy()
        apply_adc_detail(rgb.numpy(), raw[:valid_h, :valid_w].numpy(), colors.cpu().numpy(), gains)
        detail_seconds = time.perf_counter() - detail_started
    if partial_clipping:
        from .partial_clipping import correct_partial_clipping

        correction_started = time.perf_counter()
        even_h, even_w = valid_h + valid_h % 2, valid_w + valid_w % 2
        locations = correct_partial_clipping(
            accum[:, :even_h, :even_w],
            raw[:even_h, :even_w],
            colors.reshape(-1),
            shot,
            read,
            device,
        )
        optional_stats["partial_clipping"] = {
            "active_grid_locations": locations,
            "seconds": time.perf_counter() - correction_started,
        }
    if neutral_highlights or clipped_lights:
        gains = None if wb is None else torch.as_tensor(wb).detach().cpu().numpy()
        transform = None if matrix is None else torch.as_tensor(matrix).detach().cpu().numpy()
    if neutral_highlights:
        from .highlights import neutral_highlights as apply_neutral_highlights

        highlight_started = time.perf_counter()
        count = apply_neutral_highlights(
            rgb.numpy(), raw[:valid_h, :valid_w].numpy(), gains, transform
        )
        optional_stats["neutral_highlights"] = {
            "eligible_pixels": count,
            "seconds": time.perf_counter() - highlight_started,
        }
    if clipped_lights:
        from .highlights import restore_clipped_lights

        started = time.perf_counter()
        count = restore_clipped_lights(
            rgb.numpy(), raw[:valid_h, :valid_w].numpy(), gains, transform
        )
        optional_stats["clipped_lights"] = {
            "pixels": count,
            "seconds": time.perf_counter() - started,
        }
    optional_stats["adc_detail"] = {"applied": apply_detail, "seconds": detail_seconds}
    return optional_stats


def positions(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _pad_bayer(raw, height, width):
    """Extend the last complete Bayer cell at the right and bottom borders."""
    source_h, source_w = raw.shape
    if (source_h, source_w) == (height, width):
        return raw
    padded = raw.new_empty((height, width))
    padded[:source_h, :source_w].copy_(raw)
    if width > source_w:
        cols = 2 * ((source_w - 2) // 2) + torch.arange(source_w, width) % 2
        torch.index_select(raw, 1, cols, out=padded[:source_h, source_w:])
    if height > source_h:
        rows = 2 * ((source_h - 2) // 2) + torch.arange(source_h, height) % 2
        torch.index_select(padded[:source_h], 0, rows, out=padded[source_h:])
    return padded


def validate_sensor_roi(roi, shape):
    """Return integer xywh in the unrotated, visible input mosaic."""
    try:
        x, y, w, h = map(operator.index, roi)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sensor ROI requires integer x, y, width and height") from exc
    if min(x, y) < 0 or min(w, h) < 1 or x + w > shape[1] or y + h > shape[0]:
        raise ValueError("Sensor ROI must fit inside the visible mosaic")
    return x, y, w, h


def _allows_half_preview(tiles):
    """Keep native DINO context when any companion tile has broad sensor clipping."""
    return all(
        np.count_nonzero(tile >= HIGHLIGHT_THRESHOLD) < tile.size * NATIVE_PREVIEW_CLIP_FRACTION
        for tile in tiles
    )


def _budget_native_previews(batches, mosaic, tile, limit):
    """Keep ordinary adaptive choices when the whole frame fits the native DINO budget."""
    bright = set()
    native_tiles = 0
    for (dtype, skip_context), group in batches:
        if (
            dtype == "float16"
            and not skip_context
            and not _allows_half_preview(mosaic[y : y + tile, x : x + tile] for y, x in group)
        ):
            bright.add(group[0])
            native_tiles += len(group)
    return (bright if native_tiles <= limit else set()), native_tiles


def _tile_intersection(coord, tile, bounds):
    y, x = coord
    left, top, right, bottom = bounds
    return x < right and y < bottom and x + tile > left and y + tile > top


def _blend_region(accum, normalizer, output, weight, coord, bounds):
    y, x = coord
    left, top, right, bottom = bounds
    x0, x1 = max(x, left), min(x + weight.shape[1], right)
    y0, y1 = max(y, top), min(y + weight.shape[0], bottom)
    if x0 >= x1 or y0 >= y1:
        return
    dst = np.s_[..., y0 - top : y1 - top, x0 - left : x1 - left]
    src = np.s_[..., y0 - y : y1 - y, x0 - x : x1 - x]
    accum[dst].add_(output[src] * weight[src])
    normalizer[dst].add_(weight[src])


def _normalize_tile_blend(rgb, weight, row_starts, col_starts):
    """Divide the FP32 sum in place, reusing one tile-height strip of weights."""
    tile = weight.shape[0]
    height, width = rgb.shape[-2:]
    normalizer = rgb.new_empty((tile, width))
    previous_geometry = None
    first = 0
    for index, top in enumerate(row_starts):
        stop = row_starts[index + 1] if index + 1 < len(row_starts) else height
        while row_starts[first] + tile <= top:
            first += 1
        offsets = tuple(top - start for start in row_starts[first : index + 1])
        rows = stop - top
        geometry = rows, offsets
        strip = normalizer[:rows]
        if geometry != previous_geometry:
            strip.zero_()
            # Match the row-major FP32 additions, including irregular final overlaps.
            for offset in offsets:
                count = min(rows, tile - offset)
                partial_weight = weight[offset : offset + count]
                for left in col_starts:
                    strip[:count, left : left + tile].add_(partial_weight)
            previous_geometry = geometry
        rgb[:, top:stop].div_(strip)


class _CudaTilePipeline:
    """Two host slots allow ordered CPU blending during the next CUDA forward."""

    def __init__(self, host_inputs, host_outputs, device):
        self.inputs = host_inputs
        self.outputs = host_outputs
        self.device = device
        self.slot = 0
        self.pending = None

    @classmethod
    def allocate(cls, batch_size, tile, device):
        shape = (2, batch_size)
        try:
            host_inputs = torch.empty((*shape, tile, tile), dtype=torch.float32, pin_memory=True)
            host_outputs = torch.empty(
                (*shape, 3, tile, tile), dtype=torch.float32, pin_memory=True
            )
        except RuntimeError:
            # Ordinary blocking copies also work when the host cannot provide pinned memory.
            return None
        return cls(host_inputs, host_outputs, device)

    @property
    def host_bytes(self):
        return self.inputs.nbytes + self.outputs.nbytes

    def upload(self, patches):
        buf = self.inputs[self.slot, : len(patches)]
        torch.stack(patches, out=buf)
        return buf[:, None].to(self.device, non_blocking=True)

    def receive(self):
        if self.pending is None:
            return None
        event, buf, coords = self.pending
        event.synchronize()
        self.pending = None
        return buf, coords

    def queue(self, rgb, coords):
        buf = self.outputs[self.slot, : len(coords)]
        # The following forward can run while the CPU consumes this slot.
        buf.copy_(rgb, non_blocking=True)
        ready = torch.cuda.Event(blocking=True)
        ready.record(torch.cuda.current_stream(self.device))
        previous = self.receive()
        # The caller consumes the previous host slot before the next upload.
        self.pending = ready, buf, coords
        self.slot = 1 - self.slot
        return previous


@torch.inference_mode()
def restore_tiled(
    model,
    raw,
    colors,
    *,
    shot,
    read,
    tile=256,
    overlap=64,
    batch_size=4,
    device="cuda",
    wb=None,
    matrix=None,
    amp=True,
    precision="bfloat16",
    refinement_precision=None,
    self_ensemble="none",
    guard_highlights=False,
    fused_vst=False,
    cuda_graph=False,
    native_optical_graph=False,
    packed_guide_size=None,
    skip_clipped_context=False,
    adc_detail=False,
    neutral_highlights=False,
    clipped_lights=False,
    partial_clipping=False,
    flat_shading=False,
    smooth_regions=False,
    feather_overlap=False,
    residual_grain=False,
    trt_preview_limit=None,
    lens_profile=None,
    lens_grid_origin=(0, 0),
    lens_sensor_shape=None,
    roi=None,
):
    """Return CPU float32 RGB and timing. `tile`/`overlap` use sensor pixels.

    Only the raw image and float32 RGB accumulators persist on the CPU. Tile
    feature maps live on CUDA. No full-image CUDA copy, duplicated CPU/CUDA
    outputs or full-resolution feature tensors are retained on UMA systems.
    Tile coordinates preserve the CFA phase and the packed trunk's 4-pixel grid
    (32 pixels with its ConvNeXt context). Round stride down if necessary so
    the actual overlap is at least the requested overlap.
    With guard_highlights, CUDA FP16 inference uses FP32 for each tile that
    contains a normalized RAW value of at least 0.98. With skip_clipped_context,
    positive-noise tiles with at least 1/16 of samples at or above 0.98 bypass
    the DINO preview if the first two neutral channel clipping points fall
    within two thirds of a stop. The RGB trunk still sees the full Bayer tile.
    With adc_detail and explicit zero shot/read coefficients, apply the bounded
    Bayer residual and constant-cell correction after blending the full frame.
    partial_clipping estimates locally flat, partly saturated channels from Bayer samples.
    smooth_regions reconciles flat radiance and contour bias with measured
    CFA sites on a sensor-anchored grid after blending.
    clipped_lights restores the brightness of compact, jointly saturated cores.
    neutral_highlights reduces colour casts in jointly saturated white highlights.
    An optional visible-sensor xywh ROI retains the full-frame tile and batch
    geometry. Local edits receive aligned surrounding pixels before cropping.
    """
    optional_stats = {}
    half_engine = getattr(getattr(model, "context", None), "trt_half_engine", None)
    if getattr(model, "trt_receipt", None) is not None:
        trt_engines = {
            "trunk": model.pretrained_rgb.network.trt_engine,
            "dino": model.context.trt_engine,
        }
        if half_engine is not None:
            trt_engines["dino-half"] = half_engine
        initial_tiles = {name: engine.tiles for name, engine in trt_engines.items()}
    full_started = time.perf_counter()
    if tile < 32 or tile % 16 or overlap < 0 or overlap % 2 or overlap >= tile:
        raise ValueError("Tile must be >=32 and divisible by 16; overlap must be even and <tile")
    config = getattr(model, "config", None)
    alignment = (
        (32 if config.dino else 4)
        if getattr(config, "restoration_backbone", None) == "packed-isotropic"
        else 2
    )
    if getattr(config, "unfolded_multiscale", False):
        alignment = 16
    if getattr(config, "raw_spatial_features", False):
        # Preserve both packed8 attention partitions (native16) and the
        # optional ConvNeXt32 context at every tile, including the last one.
        alignment = 32 if config.dino else 16
    # Align the final, padded tile with every 128-pixel attention window as well.
    alignment = max(alignment, getattr(model, "native_tile_alignment", 2))
    if tile % alignment:
        raise ValueError(f"Tile must be divisible by this model's {alignment}-pixel grid")
    stride = (tile - overlap) // alignment * alignment
    if stride < alignment:
        raise ValueError(f"Overlap must leave at least one {alignment}-pixel grid step")
    if batch_size < 1 or min(shot, read) < 0:
        raise ValueError("Invalid batch size or noise coefficients")
    if precision not in COMPUTE_DTYPES:
        raise ValueError(f"Unknown compute precision {precision!r}")
    if self_ensemble not in ("none", "dihedral8"):
        raise ValueError(f"Unknown self-ensemble policy {self_ensemble!r}")
    frame_geometry = getattr(model, "sensor_frame_geometry", False)
    if (lens_profile is not None or frame_geometry) and (cuda_graph or self_ensemble != "none"):
        raise ValueError("Per-tile lens offsets require single-view eager inference")
    if refinement_precision is not None:
        model.set_refinement_precision(refinement_precision)
    device = torch.device(device)
    if skip_clipped_context and (
        getattr(config, "restoration_backbone", None) != "pretrained-rgb"
        or not config.dino
        or config.dino_feature_fusion != "convnext-pyramid"
        or config.late_rgb_refinement != "none"
    ):
        raise ValueError(
            "Clipped-context bypass requires a DINO pyramid RGB trunk without late refinement"
        )
    if cuda_graph and (device.type != "cuda" or self_ensemble != "none"):
        raise ValueError("CUDA tile graphs require CUDA and single-view inference")
    if fused_vst and (device.type != "cuda" or not torch.version.cuda):
        raise ValueError("Fused variance stabilization requires NVIDIA CUDA")
    use_fused_inverse = fused_vst and getattr(config, "variance_stabilization", False) and shot > 0
    if use_fused_inverse:
        from .vst import fused_table_inverse

    if guard_highlights and (
        device.type != "cuda"
        or not amp
        or precision != "float16"
        or getattr(model, "refinement_precision", "float32") != "float32"
        or getattr(config, "rgb_hidden_autocast", False)
    ):
        raise ValueError(
            "Highlight guarding requires CUDA float16, FP32 refinement and no forced hidden autocast"
        )
    if isinstance(raw, np.ndarray):
        raw = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))
    raw = raw.detach().cpu().float()
    # NumPy checks the CPU view in one SIMD pass; torch.isfinite materializes
    # several full-image intermediates on this host before the reduction.
    if raw.ndim != 2 or min(raw.shape) < 2 or not np.isfinite(raw.numpy()).all():
        raise ValueError("Raw must be a finite H×W normalized mosaic")
    original_h, original_w = raw.shape
    if roi is not None:
        roi = validate_sensor_roi(roi, raw.shape)
    h = max(tile, (original_h + alignment - 1) // alignment * alignment)
    w = max(tile, (original_w + alignment - 1) // alignment * alignment)
    raw = _pad_bayer(raw, h, w)
    row_starts, col_starts = positions(h, tile, stride), positions(w, tile, stride)
    coords = [(y, x) for y in row_starts for x in col_starts]
    # Positive weights avoid division by zero at the exterior image boundaries.
    edge = torch.hann_window(tile, periodic=False).clamp_min(0.02)
    if feather_overlap and overlap:
        # The floor of the original Hann window admits a large weight at the first
        # pixel of a new large tile. Taper its boundary across at most 16 pixels.
        distance = torch.arange(tile, dtype=torch.float32) + 0.5
        distance = torch.minimum(distance, distance.flip((0,)))
        width = min(16, overlap / 2)
        edge *= ((distance / width).clamp_max(1) * (torch.pi / 2)).sin().square()
    weight = edge[:, None] * edge[None, :]
    bounds = (0, 0, w, h)
    region_weights = None
    apply_detail = bool(adc_detail and shot == 0 and read == 0)
    if roi is not None:
        x, y, rw, rh = roi
        bounds = (x, y, x + rw, y + rh)
        if (
            apply_detail
            or partial_clipping
            or neutral_highlights
            or clipped_lights
            or flat_shading
            or smooth_regions
        ):
            # Partial clipping interpolates in 512-pixel blocks. Preserve
            # their boundaries and neighbours, including the shorter edge
            # block, to reproduce its FP32 interpolation at the same sites.
            step, halo = 8, 32
            if partial_clipping:
                from .partial_clipping import BLOCK_SIZE

                step = halo = BLOCK_SIZE
            bounds = (
                max(0, x // step * step - halo),
                max(0, y // step * step - halo),
                min(w, (x + rw + step - 1) // step * step + halo),
                min(h, (y + rh + step - 1) // step * step + halo),
            )
    left, top, right, bottom = bounds
    accum = torch.zeros(3, bottom - top, right - left, dtype=torch.float32)
    if bounds != (0, 0, w, h):
        region_weights = torch.zeros_like(accum[0])
    colors = torch.as_tensor(colors, device=device, dtype=torch.long)
    device_wb = (
        None
        if wb is None
        else torch.as_tensor(wb, device=device, dtype=torch.float32).reshape(1, 3)
    )
    device_matrix = (
        None
        if matrix is None
        else torch.as_tensor(matrix, device=device, dtype=torch.float32).reshape(1, 3, 3)
    )
    grain_filter = None
    if residual_grain:
        from .residual_grain import LUMINANCE_RETAINED, VARIANCE_FRACTION, prepare_grain_filter

        if shot or read:
            grain_filter = prepare_grain_filter(device_wb, device_matrix, device, shot, read)
        optional_stats["residual_grain"] = {
            "applied": grain_filter is not None,
            "variance_fraction": VARIANCE_FRACTION,
            "luminance_correction_retained": 1 - LUMINANCE_RETAINED,
        }
    model.eval()
    if hasattr(model, "set_noise"):
        model.set_noise(shot, read)
    frame_coefficients = None
    sensor_hw = lens_sensor_shape or (original_h, original_w)
    if frame_geometry and lens_profile is None:
        from .frame_geometry import measure_frame

        frame_coefficients = measure_frame(
            model, raw[:original_h, :original_w], colors, sensor_hw, lens_grid_origin, device
        )
        optional_stats["blind_radial_coefficients"] = frame_coefficients[0].cpu().tolist()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    compute_seconds, blend_seconds = 0.0, 0.0
    guarded_tiles = skipped_tiles = 0
    neutral_clip_ratio = None
    if skip_clipped_context:
        # A neutral surface reaches sensor white first in the channel with
        # the lowest WB gain, then in the channel with the median gain.
        gains = (1, 1, 1) if wb is None else wb
        low, middle, high = sorted(torch.as_tensor(gains, dtype=torch.float64).reshape(3).tolist())
        if not (0 < low and all(map(math.isfinite, (low, middle, high)))):
            raise ValueError("Clipped-context bypass needs positive finite white balance gains")
        neutral_clip_ratio = middle / low
    check_context = (
        skip_clipped_context
        and (shot > 0 or read > 0)
        and neutral_clip_ratio <= MAX_NEUTRAL_CLIP_RATIO
    )
    if guard_highlights or check_context:
        if colors.numel() != 4:
            raise ValueError("Highlight routing requires one Bayer pattern for the frame")
        mosaic = raw.numpy()

        def tile_policy(coord):
            y, x = coord
            region = mosaic[y : y + tile, x : x + tile]
            if check_context:
                count = np.count_nonzero(region >= HIGHLIGHT_THRESHOLD)
                return (
                    "float32" if guard_highlights and count else precision,
                    count >= region.size * CLIPPED_CONTEXT_FRACTION,
                )
            return ("float32" if region.max() >= HIGHLIGHT_THRESHOLD else precision, False)

        # Keep the original traversal and blend order even where policy changes.
        runs = groupby(coords, key=tile_policy)
    else:
        runs = [((precision, False), coords)]
    batches = ((policy, group) for policy, run in runs for group in batched(run, batch_size))
    limited_native = None
    if trt_preview_limit is not None:
        if (
            not isinstance(trt_preview_limit, int)
            or trt_preview_limit < 0
            or half_engine is None
            or device.type != "cuda"
            or not amp
            or precision != "float16"
            or half_engine.batch_size < batch_size
            or model.pretrained_rgb.network.trt_engine.tile != tile
        ):
            raise ValueError(
                "A preview limit requires a nonnegative count and matching adaptive FP16 TensorRT engines"
            )
        # Preserve the full-frame decision for every ROI, including each batch's companions.
        batches = list(batches)
        limited_native, native_tiles = _budget_native_previews(
            batches, raw.numpy(), tile, trt_preview_limit
        )
        optional_stats["trt_preview_budget"] = {
            "limit": trt_preview_limit,
            "adaptive_native_tiles_in_full_grid": native_tiles,
            "uniform_half": native_tiles > trt_preview_limit,
        }
    if region_weights is not None:
        # Numerical kernels can depend on batch size and slot, including on
        # the short final batch. Keep every companion of a contributing tile.
        batches = (
            (policy, group)
            for policy, group in batches
            if any(_tile_intersection(coord, tile, bounds) for coord in group)
        )
    evaluated_tiles = 0

    def blend(outputs, current):
        nonlocal blend_seconds
        blend_started = time.perf_counter()
        if region_weights is None:
            for output, (y, x) in zip(outputs, current):
                accum[:, y : y + tile, x : x + tile].add_(output * weight)
        else:
            for output, coord in zip(outputs, current):
                _blend_region(accum, region_weights, output, weight, coord, bounds)
        blend_seconds += time.perf_counter() - blend_started

    pipeline = None
    stream_context = nullcontext()
    engine = getattr(model, "neural_engine", None)
    if getattr(model, "trt_receipt", None) is not None:
        engine = model.pretrained_rgb.network.trt_engine
    if engine is not None and device.type == "cuda":
        # TensorRT synchronizes more often on the legacy default stream.
        # Copy each result on the producer stream, including a caller-supplied stream.
        if (
            roi is None
            and len(coords) > batch_size
            and tile == engine.tile
            and batch_size <= engine.batch_size
            and amp
            and precision == "float16"
        ):
            pipeline = _CudaTilePipeline.allocate(batch_size, tile, device)

        caller = torch.cuda.current_stream(device)
        if caller == torch.cuda.default_stream(device):
            model.trt_stream.wait_stream(caller)
            stream_context = torch.cuda.stream(model.trt_stream)
    adaptive_preview = (
        half_engine is not None
        and device.type == "cuda"
        and amp
        and model.pretrained_rgb.network.trt_engine.tile == tile
    )
    frame_predictor = model
    if native_optical_graph:
        from .naf_engine import NARROW_SIZES
        from .tile_graph import NativeOpticalReplay

        if (
            lens_profile is None or frame_geometry or cuda_graph or guard_highlights
            or skip_clipped_context or self_ensemble != "none" or not amp
            or device.type != "cuda" or precision != "float16" or tile not in NARROW_SIZES
            or batch_size != 1
        ):
            raise ValueError("Native optical capture requires single-view local CUDA FP16 lens tiles")
        frame_predictor = NativeOpticalReplay(model)
    if packed_guide_size is not None and (
        getattr(config, "restoration_backbone", None) != "packed-unfolded"
        or not config.dino
        or not isinstance(packed_guide_size, int)
        or packed_guide_size < 32
    ):
        raise ValueError("A custom scene preview requires a DINO packed model and size >=32")
    if getattr(config, "restoration_backbone", None) == "packed-unfolded":
        from .unfolded import preview_shape, scene_preview

        # Pool each strided CFA plane directly. A 102 MP upload for a 32px guide is avoidable.
        half_h, half_w = (original_h + 1) // 2, (original_w + 1) // 2
        limit = packed_guide_size or (224 if config.dino else 32)
        side = preview_shape(half_h, half_w, limit)
        optional_stats["packed_guide_shape"] = list(side)
        low = torch.stack(
            [
                F.adaptive_avg_pool2d(raw[dy : 2 * half_h : 2, dx : 2 * half_w : 2][None], side)[0]
                for dy in range(2)
                for dx in range(2)
            ]
        )[None].to(device)
        balance = device_wb if device_wb is not None else low.new_ones(1, 3)
        transform = (
            device_matrix if device_matrix is not None else torch.eye(3, device=device)[None]
        )
        guide = scene_preview(low, colors.reshape(1, 4), balance, transform, limit)
        with amp_context(device, amp, dtype=precision):
            embedding = model.packed_scene_embedding(guide)
        frame_predictor = partial(model, scene_embedding=embedding)
    graphs = {}
    graph_tiles = {}
    with stream_context:
        for (dtype, skip_context), current in batches:
            evaluated_tiles += len(current)
            compute_started = time.perf_counter()
            if guard_highlights and dtype == "float32":
                guarded_tiles += len(current)
            predictor = frame_predictor
            half_preview = False
            if skip_context:
                skipped_tiles += len(current)
                predictor = partial(model, use_context=False)
            elif adaptive_preview and dtype == "float16" and len(current) <= half_engine.batch_size:
                # Keep the same companion tiles, including when restoring an ROI.
                # A bright tile retains native context for its entire inference batch.
                use_half = (
                    current[0] not in limited_native
                    if limited_native is not None
                    else _allows_half_preview(
                        raw[y : y + tile, x : x + tile].numpy() for y, x in current
                    )
                )
                if use_half:
                    half_preview = True
                    predictor = partial(model, half_preview=True)
            # Pack only each active batch on the device, avoiding a second 100 MP
            # host allocation and a full-image pixel-unshuffle pass.
            patches = [raw[y : y + tile, x : x + tile] for y, x in current]
            mosaic_batch = (
                pipeline.upload(patches)
                if pipeline is not None
                else torch.stack(patches)[:, None].to(device)
            )
            tiles = pack(mosaic_batch)
            del mosaic_batch
            if device.type == "cuda":
                tiles = tiles.contiguous(memory_format=torch.channels_last)
            variance = tiles.clamp_min(0) * shot + read
            batch_colors = (
                colors[None].expand(len(current), -1)
                if colors.ndim == 1
                else colors.expand(len(current), -1)
            )
            batch_wb = None if device_wb is None else device_wb.expand(len(current), -1)
            batch_matrix = (
                None if device_matrix is None else device_matrix.expand(len(current), -1, -1)
            )
            with (
                amp_context(device, amp, dtype=dtype),
                fused_table_inverse() if use_fused_inverse else nullcontext(),
            ):
                if self_ensemble == "dihedral8":
                    from .self_ensemble import predict_dihedral8

                    outputs = predict_dihedral8(
                        predictor, tiles, variance, batch_colors, batch_wb, batch_matrix
                    )
                elif cuda_graph:
                    from .tile_graph import TileGraph

                    key = (len(current), dtype, skip_context, half_preview)
                    inputs = tiles, variance, batch_colors, batch_wb, batch_matrix
                    if key not in graphs:
                        before = (
                            {name: engine.tiles for name, engine in trt_engines.items()}
                            if getattr(model, "trt_receipt", None)
                            else {}
                        )
                        graphs[key] = TileGraph(predictor, inputs)
                        graph_tiles[key] = {
                            name for name, n in before.items() if trt_engines[name].tiles > n
                        }
                        for name, initial in before.items():
                            trt_engines[name].counts.tiles = initial
                    outputs = graphs[key](*inputs)
                    for name in graph_tiles[key]:
                        trt_engines[name].counts.tiles = trt_engines[name].tiles + len(current)
                elif lens_profile is not None or frame_geometry:
                    from .bayer_geometry import tile_offsets

                    ox, oy = lens_grid_origin
                    tile_origins = [(y + oy, x + ox) for y, x in current]
                    optics = {}
                    if lens_profile is not None:
                        optics["lens_offsets"] = tile_offsets(tiles, tile_origins, sensor_hw, lens_profile)
                    if frame_geometry:
                        from .frame_geometry import sensor_frame

                        optics["sensor_frame"] = sensor_frame(
                            [(x, y) for y, x in tile_origins], sensor_hw, device=device
                        )
                        optics["frame_coefficients"] = frame_coefficients
                    outputs = predictor(tiles, variance, batch_colors, batch_wb, batch_matrix, **optics)
                else:
                    outputs = predictor(tiles, variance, batch_colors, batch_wb, batch_matrix)
            outputs = outputs.float()
            if grain_filter is not None:
                outputs = grain_filter(outputs)
            ready = (
                pipeline.queue(outputs, current)
                if pipeline is not None
                else (outputs.cpu(), current)
            )
            compute_seconds += time.perf_counter() - compute_started
            if ready is not None:
                blend(*ready)
        if pipeline is not None:
            compute_started = time.perf_counter()
            ready = pipeline.receive()
            compute_seconds += time.perf_counter() - compute_started
            if ready is not None:
                blend(*ready)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    normalization_started = time.perf_counter()
    if region_weights is None:
        _normalize_tile_blend(accum, weight, row_starts, col_starts)
        normalizer_bytes = tile * w * accum.element_size()
    else:
        accum.div_(region_weights)
        normalizer_bytes = region_weights.numel() * region_weights.element_size()
    normalization_seconds = time.perf_counter() - normalization_started
    tile_seconds = time.perf_counter() - started
    valid_h, valid_w = min(original_h, bottom) - top, min(original_w, right) - left
    rgb = accum[:, :valid_h, :valid_w]
    if flat_shading:
        from .flat_shading import correct_flat_shading

        plane_started = time.perf_counter()
        blocks = correct_flat_shading(
            rgb,
            raw[:original_h, :original_w],
            colors.tolist(),
            shot,
            read,
            origin=(left, top),
            device=device,
        )
        optional_stats["flat_shading"] = {
            "supported_grid_samples_in_extent": blocks,
            "seconds": time.perf_counter() - plane_started,
        }
    if smooth_regions:
        from .flat_shading import restore_smooth_regions

        started_smooth = time.perf_counter()
        support = restore_smooth_regions(
            rgb,
            raw[:original_h, :original_w],
            colors.tolist(),
            shot,
            read,
            origin=(left, top),
            device=device,
        )
        optional_stats["smooth_regions"] = {
            "supported_grid_samples_in_extent": support,
            "seconds": time.perf_counter() - started_smooth,
        }
    raw = raw[top:bottom, left:right]
    optional_stats.update(
        _apply_sensor_edits(
            accum,
            raw,
            colors,
            (valid_h, valid_w),
            shot=shot,
            read=read,
            device=device,
            wb=wb,
            matrix=matrix,
            apply_detail=apply_detail,
            partial_clipping=partial_clipping,
            neutral_highlights=neutral_highlights,
            clipped_lights=clipped_lights,
        )
    )
    if getattr(model, "trt_receipt", None) is not None:
        optional_stats["tensorrt"] = {
            **model.trt_receipt,
            "evaluated_tiles": {
                name: engine.tiles - initial_tiles[name] for name, engine in trt_engines.items()
            },
        }
    if hasattr(model, "packed_engine_receipt"):
        optional_stats["packed_tensorrt"] = model.packed_engine_receipt
    if roi is not None:
        x, y, rw, rh = roi
        rgb = rgb[:, y - top : y - top + rh, x - left : x - left + rw]
        optional_stats["sensor_roi"] = {
            "xywh": list(roi),
            "blend_xywh": [left, top, right - left, bottom - top],
            "full_grid_tiles": len(coords),
        }
    return rgb, {
        **optional_stats,
        "seconds": time.perf_counter() - full_started,
        "tile_seconds": tile_seconds,
        "compute_transfer_seconds": compute_seconds,
        "blend_seconds": blend_seconds,
        "normalization_seconds": normalization_seconds,
        "normalizer_bytes": normalizer_bytes,
        "pinned_tile_staging_bytes": pipeline.host_bytes if pipeline is not None else 0,
        "processed_megapixels": evaluated_tiles * tile * tile / 1e6,
        "megapixels": original_h * original_w / 1e6,
        "tiles": evaluated_tiles,
        "tile": tile,
        "overlap": overlap,
        "tile_grid_alignment": alignment,
        "tile_stride": stride,
        **({"feather_overlap_pixels": min(16, overlap / 2)} if feather_overlap else {}),
        "batch_size": batch_size,
        "self_ensemble": self_ensemble,
        "model_views_per_tile": (8 if self_ensemble == "dihedral8" else 1)
        * (2 if getattr(model, "paired_views", False) else 1),
        "clipped_context": {
            "threshold": HIGHLIGHT_THRESHOLD,
            "minimum_fraction": CLIPPED_CONTEXT_FRACTION,
            "neutral_clip_ratio": neutral_clip_ratio,
            "maximum_neutral_clip_ratio": MAX_NEUTRAL_CLIP_RATIO,
            "bypassed_tiles": skipped_tiles,
        }
        if skip_clipped_context
        else None,
        "fused_vst_inverse": bool(use_fused_inverse),
        "highlight_guard": {"threshold": HIGHLIGHT_THRESHOLD, "fp32_tiles": guarded_tiles}
        if guard_highlights
        else None,
        "compute_precision": precision if amp and device.type == "cuda" else "float32",
        "refinement_compute_precision": getattr(model, "refinement_precision", "float32")
        if device.type == "cuda"
        else "float32",
        "memory_format": "channels_last" if device.type == "cuda" else "contiguous",
        "cuda_tile_graphs": len(graphs) + int(native_optical_graph and frame_predictor.graph is not None),
        "peak_cuda_gb": torch.cuda.max_memory_allocated(device) / 1e9
        if device.type == "cuda"
        else 0,
    }


def _stage_tiled_cuda(model, device):
    """Prepare channels-last weights on the host and enqueue pinned uploads."""
    model.to(memory_format=torch.channels_last)
    use_pinned = True

    def transfer(tensor):
        nonlocal use_pinned
        if use_pinned and tensor.device.type == "cpu" and tensor.layout == torch.strided:
            try:
                tensor = tensor.pin_memory()
            except RuntimeError:
                # Keep ordinary blocking transfers available if pinning is unavailable.
                use_pinned = False
        return tensor.to(device, non_blocking=use_pinned)

    with torch.cuda.device(device):
        model._apply(transfer)
        torch.cuda.current_stream().synchronize()
    return model


def load_checkpoint(
    path,
    device="cpu",
    *,
    refinement_precision="float32",
    tiled_inference=False,
    defer_frozen_dino=False,
    expected_sha256=None,
):
    from .model import JointDemosaic, ModelConfig

    # Hash the same opened inode that was loaded, even if a live trainer
    # atomically replaces its last.pt pathname while the model is loading.
    with Path(path).open("rb") as handle:
        verified = None
        if expected_sha256:
            verified = hashlib.file_digest(handle, "sha256").hexdigest()
            if verified != expected_sha256:
                raise ValueError(
                    f"Unexpected checkpoint SHA256 for {path}. Check the selected model weights."
                )
            handle.seek(0)
        if Path(path).suffix == ".safetensors":
            from .inference_checkpoint import load_safetensors

            checkpoint = load_safetensors(handle)
        else:
            checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
        handle.seek(0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            digest = None if verified else pool.submit(hashlib.file_digest, handle, "sha256")
            config = ModelConfig.from_checkpoint(checkpoint["model_config"])
            weights = checkpoint["ema"] if "ema" in checkpoint else checkpoint["model"]
            backbone = None
            if (
                defer_frozen_dino
                and config.dino
                and config.dino_feature_fusion == "convnext-pyramid"
                and not any(k.startswith("context.backbone.") for k in weights)
            ):
                from .dino_pyramid import pinned_inference_backbone

                backbone = pinned_inference_backbone(config)
            model = (
                JointDemosaic(config)
                if backbone is None
                else JointDemosaic(config, pyramid_backbone=backbone)
            )
            checkpoint["loaded_sha256"] = verified or digest.result().hexdigest()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or any(not key.startswith("context.backbone.") for key in missing):
        raise ValueError(f"Incompatible checkpoint: missing={missing}, unexpected={unexpected}")
    model.set_refinement_precision(refinement_precision)
    if tiled_inference and torch.device(device).type == "cuda":
        return _stage_tiled_cuda(model, torch.device(device)), checkpoint
    return model.to(device), checkpoint
