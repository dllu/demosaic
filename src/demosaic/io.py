"""Read RAWs without modifying originals; write explicitly tagged 16-bit TIFFs."""

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile

from .formats import bayer_phases
from .safety import inference_path


@dataclass
class RawMetadata:
    source: str
    camera: str
    pattern: str
    black_levels: list[float]
    white_levels: list[float]
    white_balance: list[float]
    camera_to_srgb: list[list[float]]
    flip: int
    iso: float | None = None
    adc_white_level: float | None = None
    make: str | None = None
    xyz_to_camera: list[list[float]] | None = None


def camera_matrix(cam_xyz):
    """Match LibRaw cam_xyz_coeff: normalized sRGB->camera, then inverse.

    Despite rawpy's ambiguous property name, LibRaw's cam_xyz is not a
    camera->XYZ matrix to transpose directly. See src/utils/utils_dcraw.cpp.
    """
    srgb_to_xyz = np.array(
        [
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227],
        ]
    )
    srgb_to_camera = np.asarray(cam_xyz, dtype=np.float64)[:3] @ srgb_to_xyz
    white = srgb_to_camera.sum(axis=1)
    if np.any(white <= 1e-8) or not np.isfinite(srgb_to_camera).all():
        raise ValueError("RAW has no usable XYZ-to-camera color matrix")
    return np.linalg.inv(srgb_to_camera / white[:, None])


def exif_identity(path):
    """Optional read-only identity extraction; no EXIF writes or sidecars."""
    if not shutil.which("exiftool"):
        return {}
    result = subprocess.run(
        ["exiftool", "-j", "-Make", "-Model", "-ISO", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(result.stdout)[0]


def _normalize_bayer(codes, black, whites):
    image = np.empty(codes.shape, dtype=np.float32)
    span = whites - black
    common = np.all(black == black[0]) and np.all(span == span[0])

    def normalize_rows(y):
        # An even strip height preserves the four CFA phases at every boundary.
        src = codes[y : y + 32]
        dst = image[y : y + 32]
        if common:
            np.subtract(src, black[0], dtype=np.float32, out=dst)
            dst /= span[0]
        else:
            for i in range(4):
                phase = np.s_[i // 2 :: 2, i % 2 :: 2]
                np.subtract(src[phase], black[i], dtype=np.float32, out=dst[phase])
                dst[phase] /= span[i]

    starts = range(0, len(codes), 32)
    if codes.size < 8_000_000:
        for y in starts:
            normalize_rows(y)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(normalize_rows, starts))
    return image


def read_raw(path):
    import rawpy

    path = Path(path).resolve()
    with rawpy.imread(str(path)) as raw:
        if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
            raise ValueError("Only ordinary 2×2 Bayer RAWs are currently supported")
        ids = np.array(
            [
                raw.raw_color(raw.sizes.top_margin + y, raw.sizes.left_margin + x)
                for y in range(2)
                for x in range(2)
            ]
        )
        description = raw.color_desc.decode("ascii")
        pattern = "".join(description[int(i)] for i in ids)
        bayer_phases(pattern)  # Reject RGBE, monochrome or other non-Bayer data.
        black = np.asarray(raw.black_level_per_channel, dtype=np.float32)[ids]
        channel_white = raw.camera_white_level_per_channel
        whites = np.asarray(channel_white or [raw.white_level] * 4, dtype=np.float32)[ids]
        whites = np.where(whites > black, whites, raw.white_level)
        if np.any(whites <= black):
            raise ValueError("Invalid RAW black/white levels")
        # Retain black-subtracted negative read noise until the model sees it.
        image = _normalize_bayer(raw.raw_image_visible, black, whites)
        gains = np.asarray(raw.camera_whitebalance[:3], dtype=np.float64)
        if not np.all(np.isfinite(gains)) or np.any(gains <= 0):
            gains = np.asarray(raw.daylight_whitebalance[:3], dtype=np.float64)
        gains /= gains[1]
        identity = exif_identity(path)
        xyz_to_camera = raw.rgb_xyz_matrix[:3]
        if (
            not np.any(xyz_to_camera)
            and str(identity.get("Make", "")).casefold() == "fujifilm"
            and str(identity.get("Model", "")).replace(" ", "").upper() == "GFX100RF"
        ):
            # LibRaw colordata.cpp at 4ebe3c74767b979d35736d8de029a9ccf594acd3.
            # Some builds decode this RAF but return a zero matrix for its unspaced model name.
            xyz_to_camera = (
                np.array([[12806, -5779, -1110], [-3546, 11507, 2318], [-177, 996, 5715]]) / 10000
            )
        matrix = camera_matrix(xyz_to_camera)
        meta = RawMetadata(
            str(path),
            identity.get("Model", "Unknown"),
            pattern,
            black.tolist(),
            whites.tolist(),
            gains.tolist(),
            matrix.tolist(),
            int(raw.sizes.flip),
            identity.get("ISO"),
            float(raw.white_level),
            identity.get("Make"),
            xyz_to_camera.tolist(),
        )
    return image, meta


def orient(array, flip):
    if flip == 3:
        return np.rot90(array, 2)
    if flip == 5:
        return np.rot90(array, 1)
    if flip == 6:
        return np.rot90(array, 3)
    return array


def write_rgb16(
    path, rgb, *, metadata=None, color_space="linear-camera-RGB", flip=0, linear_headroom=1.0
):
    """Round once to tagged 16-bit TIFF, with bounded strip-sized temporaries."""
    if not np.isfinite(linear_headroom) or linear_headroom < 1:
        raise ValueError("Linear headroom must be finite and at least one")
    if linear_headroom != 1 and color_space != "linear-camera-RGB":
        raise ValueError("Linear headroom applies only to camera-linear RGB")
    _write_strips(
        path,
        rgb,
        metadata=metadata,
        color_space=color_space,
        flip=flip,
        linear_headroom=float(linear_headroom),
    )


def write_preview16(path, rgb, wb=None, matrix=None, *, metadata=None, flip=0):
    """Render CPU camera RGB (3×H×W) to an oriented, color-managed sRGB16 TIFF."""
    import torch

    from .color import render

    wb = None if wb is None else torch.as_tensor(wb, dtype=torch.float32).reshape(1, 3)
    matrix = (
        None if matrix is None else torch.as_tensor(matrix, dtype=torch.float32).reshape(1, 3, 3)
    )

    def render_strip(block):
        # A rotated NumPy view can have negative strides. Only make the
        # active output strip contiguous before applying the camera transform.
        chw = torch.from_numpy(np.ascontiguousarray(block.transpose(2, 0, 1)))
        return render(chw[None], wb, matrix)[0].permute(1, 2, 0).numpy()

    _write_strips(
        path,
        rgb.permute(1, 2, 0).numpy(),
        metadata=metadata,
        color_space="sRGB",
        flip=flip,
        transform=render_strip,
    )


def _encode_rgb16_strip(source, *, linear_headroom, dtype):
    work_dtype = np.result_type(source.dtype, np.float32, np.min_scalar_type(linear_headroom))
    # Keep the arithmetic buffer cache-sized even for wide, planar source views.
    row_bytes = source.shape[1] * 3 * work_dtype.itemsize
    rows = min(len(source), max(1, (1 << 20) // max(1, row_bytes)))
    buffer = np.empty((rows, source.shape[1], 3), dtype=work_dtype)
    encoded = np.empty(source.shape, dtype=dtype)
    for y in range(0, len(source), rows):
        chunk = source[y : y + rows]
        if not np.isfinite(chunk).all():
            raise ValueError("Expected finite H×W×3 RGB")
        block = buffer[: len(chunk)]
        np.clip(chunk, 0, linear_headroom, out=block, dtype=work_dtype)
        if linear_headroom != 1:
            block /= linear_headroom
        block *= 65535
        np.rint(block, out=encoded[y : y + rows], casting="unsafe")
    return encoded.tobytes()


def rgb16_strips(array, rows_per_strip, linear_headroom, *, dtype=np.uint16, transform=None):
    """Quantize in order one strip at a time, splitting large photos across four workers."""
    strips = (array[y : y + rows_per_strip] for y in range(0, len(array), rows_per_strip))
    if transform is not None:
        strips = map(transform, strips)
    encode = partial(_encode_rgb16_strip, linear_headroom=linear_headroom, dtype=dtype)
    height, width = array.shape[:2]
    strip_rows = min(rows_per_strip, height)
    if height * width < 4_000_000 or strip_rows * width < 65_536 or strip_rows < 4:
        yield from map(encode, strips)
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        for strip in strips:
            # Finish using this strip before requesting the next transformed view.
            rows = (len(strip) + 3) // 4
            pieces = (strip[y : y + rows] for y in range(0, len(strip), rows))
            yield b"".join(pool.map(encode, pieces))


def _write_strips(path, rgb, *, metadata, color_space, flip, transform=None, linear_headroom=1.0):
    path = inference_path(path)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not all(rgb.shape):
        raise ValueError("Expected finite H×W×3 RGB")
    rows_per_strip = 128
    path.parent.mkdir(parents=True, exist_ok=True)
    array = orient(rgb, flip)

    description = {
        "color_space": color_space,
        "bits_per_sample": 16,
        "metadata": asdict(metadata) if isinstance(metadata, RawMetadata) else metadata,
    }
    if linear_headroom != 1:
        # camera RGB = stored uint16 * linear_headroom / 65535.
        description["linear_headroom"] = linear_headroom
    tags = []
    if color_space == "sRGB":
        from PIL import ImageCms

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        tags.append((34675, "B", len(profile), profile, False))
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tifffile.imwrite(
            temporary,
            rgb16_strips(array, rows_per_strip, linear_headroom, transform=transform),
            shape=array.shape,
            dtype=np.uint16,
            rowsperstrip=rows_per_strip,
            photometric="rgb",
            metadata=None,
            description=json.dumps(description),
            extratags=tags,
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
