"""Scene-linear RGB16 DNG export and full-resolution darktable JPEG previews."""

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import tifffile

from .io import RawMetadata, rgb16_strips
from .safety import writable_path

DT = "{http://darktable.sf.net/}"
NAMESPACES = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "exif": "http://ns.adobe.com/exif/1.0/",
    "xmpMM": "http://ns.adobe.com/xap/1.0/mm/",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "darktable": DT[1:-1],
    "dc": "http://purl.org/dc/elements/1.1/",
    "lr": "http://ns.adobe.com/lightroom/1.0/",
}


def export_path(path, *, output_root=None, source=None, overwrite=False):
    """Keep default storage policy; explicitly selected output roots are local overrides.

    The batch exporter requires an output directory, so the user can explicitly
    authorize destinations such as ~/pictures/composites without changing the
    repository-wide safety policy. Original source directories remain read-only.
    """
    path = Path(path).expanduser().resolve()
    if output_root is None:
        path = writable_path(path)
    else:
        root = Path(output_root).expanduser().resolve()
        if not path.is_relative_to(root):
            raise ValueError("Export must stay inside the selected output directory")
    for root in (
        Path("/mnt/external/qi"),
        Path("/mnt/dataz/pictures/raw"),
        Path.home() / "pictures/raw",
    ):
        if path == root or path.is_relative_to(root.resolve()):
            raise ValueError("Original photo directories are read-only")
    if source is not None:
        original = Path(source).expanduser().resolve()
        if (
            path == original
            or path.parent == original.parent
            or path.is_relative_to(original.parent)
        ):
            raise ValueError("Export must not write into its source directory")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    return path


def _rationals(values):
    return tuple(
        v for x in np.asarray(values).ravel() for v in (round(float(x) * 1_000_000), 1_000_000)
    )


def write_dng(
    path,
    rgb,
    *,
    metadata: RawMetadata,
    linear_headroom=1.0,
    provenance=None,
    xmp=None,
    output_root=None,
    overwrite=False,
):
    """Write unbalanced H×W×3 camera RGB, rounded once into an uncompressed DNG.

    Store the original XYZ->camera matrix, inverse WB and orientation as tags.
    No display transform, resampling, source CFA tags or sensor black levels are
    baked into the already demosaiced pixels. Codes span camera values
    [0, linear_headroom]. BaselineExposure records the gain in EV.
    """
    path = export_path(path, output_root=output_root, source=metadata.source, overwrite=overwrite)
    if path.suffix.lower() != ".dng":
        raise ValueError("Linear DNG output must have a .dng extension")
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape) <= 0:
        raise ValueError("Expected finite H×W×3 camera RGB")
    if not math.isfinite(linear_headroom) or linear_headroom < 1:
        raise ValueError("Linear headroom must be finite and at least one")
    matrix = np.asarray(metadata.xyz_to_camera, dtype=np.float64)
    wb = np.asarray(metadata.white_balance, dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or abs(np.linalg.det(matrix)) < 1e-10
        or wb.shape != (3,)
        or not np.isfinite(wb).all()
        or np.any(wb <= 0)
    ):
        raise ValueError(
            "DNG requires a usable XYZ-to-camera matrix and positive RGB white balance"
        )
    if metadata.flip not in (0, 3, 5, 6):
        raise ValueError("Unsupported RAW orientation")
    height, width, _ = rgb.shape
    model = metadata.camera
    make = metadata.make or "Unknown"
    unique_model = model if model.lower().startswith(make.lower()) else f"{make} {model}"
    tags = [
        (271, "s", 0, make, False),
        (272, "s", 0, model, False),
        (274, "H", 1, {0: 1, 3: 3, 5: 8, 6: 6}[metadata.flip], False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, unique_model, False),
        (50713, "H", 2, (1, 1), False),
        (50714, "2I", 3, (0, 1, 0, 1, 0, 1), False),
        (50717, "I", 3, (65535, 65535, 65535), False),
        (50718, "2I", 2, (1, 1, 1, 1), False),
        (50719, "I", 2, (0, 0), False),
        (50720, "I", 2, (width, height), False),
        (50721, "2i", 9, _rationals(matrix), False),
        (50728, "2I", 3, _rationals(1 / wb), False),
        (
            50730,
            "2i",
            1,
            (0, 1) if linear_headroom == 1 else _rationals([math.log2(linear_headroom)]),
            False,
        ),
        (50778, "H", 1, 21, False),  # LibRaw's matrix is calibrated at D65.
        (50827, "s", 0, Path(metadata.source).name, False),
        (50829, "I", 4, (0, 0, height, width), False),
    ]
    if xmp:
        tags.append((700, "B", len(xmp), xmp, False))

    description = {
        "color_space": "linear-camera-RGB",
        "bits_per_sample": 16,
        "raw_metadata": asdict(metadata),
        "provenance": provenance,
    }
    if linear_headroom != 1:
        description["linear_headroom"] = float(linear_headroom)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".dng.tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        tifffile.imwrite(
            temporary,
            rgb16_strips(rgb, 64, linear_headroom, dtype="<u2"),
            shape=rgb.shape,
            dtype="<u2",
            byteorder="<",
            photometric=34892,
            planarconfig="contig",
            rowsperstrip=64,
            subfiletype=0,
            metadata=None,
            description=json.dumps(description),
            software="demosaic linear RGB16 DNG",
            extratags=tags,
        )
        if overwrite:
            temporary.replace(path)
        else:
            os.link(temporary, path)  # Do not clobber a concurrent export.
    finally:
        temporary.unlink(missing_ok=True)
    return path


def adapt_darktable_xmp(data, *, linear_headroom=1.0):
    """Map DNG codes to scene exposure before applying the original color edits."""
    if not 1 <= linear_headroom <= 65535:
        raise ValueError("darktable RAW preparation needs a linear headroom between 1 and 65535")
    nominal_white = round(65535 / linear_headroom)
    raw_params = struct.pack("<4i4H2I", 0, 0, 0, 0, 0, 0, 0, 0, nominal_white, 0).hex()
    root = ET.fromstring(data)
    found = False
    for node in root.iter():
        operation = node.get(DT + "operation")
        found |= operation is not None
        if operation == "rawprepare":
            if node.get(DT + "modversion") != "2":
                raise ValueError(
                    "Unsupported darktable rawprepare version; refusing to reuse sensor levels/crop"
                )
            node.set(DT + "params", raw_params)
        if operation in {
            "rawprepare",
            "demosaic",
            "rawdenoise",
            "denoiseprofile",
            "hotpixels",
            "highlights",
        }:
            node.set(
                DT + "enabled", "1" if operation == "rawprepare" and linear_headroom > 1 else "0"
            )
        for key in ("history_auto_hash", "history_current_hash", "history_basic_hash"):
            node.attrib.pop(DT + key, None)
    if not found:
        raise ValueError("XMP does not contain a darktable editing history")
    if linear_headroom > 1:
        # The history may omit rawprepare or contain it only in the undo tail.
        # Insert calibration before active edits, keeping masks and undo aligned.
        rdf = "{" + NAMESPACES["rdf"] + "}"
        parent = root.find(f".//{rdf}Description[{DT}history]")
        if parent is None:
            raise ValueError("Expected a darktable RDF history for highlight headroom")
        history = parent.find(f"{DT}history/{rdf}Seq")
        if history is None:
            raise ValueError("Expected a darktable RDF history sequence")
        end_key = DT + "history_end"
        end = int(parent.get(end_key, parent.findtext(end_key, str(len(history)))))
        if not any(
            n.get(DT + "operation") == "rawprepare" and int(n.get(DT + "num", str(i))) < end
            for i, n in enumerate(history)
        ):
            for i, node in enumerate(history):
                node.set(DT + "num", str(int(node.get(DT + "num", str(i))) + 1))
            for mask in parent.findall(f"{DT}masks_history/{rdf}Seq/{rdf}li"):
                mask_key = DT + "mask_num"
                if mask_key in mask.attrib:
                    mask.set(mask_key, str(int(mask.get(mask_key)) + 1))
                elif (value := mask.find(mask_key)) is not None:
                    value.text = str(int(value.text) + 1)
            attrs = {
                "num": "0",
                "operation": "rawprepare",
                "modversion": "2",
                "params": raw_params,
                "enabled": "1",
                "multi_priority": "0",
            }
            history.insert(0, ET.Element(rdf + "li", {DT + k: v for k, v in attrs.items()}))
            if (value := parent.find(end_key)) is not None:
                value.text = str(end + 1)
            else:
                parent.set(end_key, str(end + 1))
    # darktable detects its sidecars using the literal xmlns:darktable prefix.
    for prefix, uri in NAMESPACES.items():
        ET.register_namespace(prefix, uri)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def copy_capture_metadata(source, destination):
    """Optional EXIF copy, with an explicit capture-tag allowlist (no image tags)."""
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Capture metadata destination must differ from its source")
    if not shutil.which("exiftool"):
        return False
    tags = (
        "Make",
        "Model",
        "Artist",
        "Copyright",
        "DateTimeOriginal",
        "CreateDate",
        "OffsetTimeOriginal",
        "SubSecTimeOriginal",
        "ExposureTime",
        "FNumber",
        "ISO",
        "ExposureBiasValue",
        "ExposureProgram",
        "MeteringMode",
        "FocalLength",
        "FocalLengthIn35mmFormat",
        "LensMake",
        "LensModel",
        "LensInfo",
        "LensSerialNumber",
        "SerialNumber",
        "GPS:all",
    )
    subprocess.run(
        [
            "exiftool",
            "-overwrite_original",
            "-TagsFromFile",
            str(source),
            *["-" + tag for tag in tags],
            str(destination),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return True


def render_darktable_jpeg(
    dng,
    source_xmp,
    output,
    *,
    executable="darktable-cli",
    output_root=None,
    quality=97,
    overwrite=False,
):
    """Render adapted XMP edits at native resolution with isolated temporary state.

    Return the adapted sidecar path. CPU rendering avoids competing with CUDA
    restoration jobs. Render failures publish neither a JPEG nor a sidecar.
    """
    dng, source_xmp = Path(dng).resolve(), Path(source_xmp).resolve()
    output = export_path(output, output_root=output_root, source=source_xmp, overwrite=overwrite)
    sidecar = export_path(
        Path(str(dng) + ".xmp"), output_root=output_root, source=source_xmp, overwrite=overwrite
    )
    if output.suffix.lower() not in {".jpg", ".jpeg"} or not 1 <= quality <= 100:
        raise ValueError("Expected a JPEG destination and quality in [1,100]")
    if output in {dng, source_xmp} or sidecar == source_xmp:
        raise ValueError("Preview must not overwrite its inputs")
    binary = shutil.which(str(executable))
    if binary is None:
        raise FileNotFoundError(f"darktable-cli not found: {executable}")
    with tifffile.TiffFile(dng) as image:
        page = image.pages[0]
        try:
            description = json.loads(page.description)
        except (TypeError, ValueError):
            description = {}
        scale = description.get("linear_headroom", 1.0) if isinstance(description, dict) else 1.0
        expected_size = (page.imagewidth, page.imagelength)
        if page.tags[274].value in (5, 6, 7, 8):
            expected_size = expected_size[::-1]
    data = adapt_darktable_xmp(source_xmp.read_bytes(), linear_headroom=scale)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dng-preview-", dir=output.parent) as temporary:
        work = Path(temporary)
        xmp = work / "edits.xmp"
        xmp.write_bytes(data)
        jpeg = work / "preview.jpg"
        environment = os.environ.copy()
        environment.update(
            {
                "TMPDIR": str(work),
                "XDG_CACHE_HOME": str(work / "cache"),
                "XDG_CONFIG_HOME": str(work / "config"),
                "OMP_NUM_THREADS": "4",
            }
        )
        command = [
            binary,
            str(dng),
            str(xmp),
            str(jpeg),
            "--width",
            "0",
            "--height",
            "0",
            "--hq",
            "true",
            "--upscale",
            "false",
            "--apply-custom-presets",
            "false",
            "--icc-type",
            "sRGB",
            "--core",
            "--library",
            ":memory:",
            "--disable-opencl",
            "--configdir",
            str(work / "config"),
            "--cachedir",
            str(work / "cache"),
            "--tmpdir",
            str(work),
            "--conf",
            "write_sidecar_files=never",
            "--conf",
            f"plugins/imageio/format/jpeg/quality={quality}",
            "--conf",
            "plugins/imageio/format/jpeg/subsample=1",
        ]
        result = subprocess.run(
            command, env=environment, capture_output=True, text=True, check=False
        )
        if result.returncode:
            raise RuntimeError(f"darktable export failed:\n{result.stdout}\n{result.stderr}")
        from PIL import Image

        with Image.open(jpeg) as image:
            image.load()
            if image.size != expected_size or not image.info.get("icc_profile"):
                raise ValueError(
                    "darktable JPEG changed native dimensions or omitted its ICC profile"
                )
        if overwrite:
            jpeg.replace(output)
        else:
            os.link(jpeg, output)
        staged_sidecar = work / "adapted.dng.xmp"
        staged_sidecar.write_bytes(data)
        if overwrite:
            staged_sidecar.replace(sidecar)
        else:
            os.link(staged_sidecar, sidecar)
    return sidecar
