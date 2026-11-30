"""Decode Bayer RAWs and single-channel arrays without changing sensor coordinates."""

import time

import numpy as np


def read_input(args, profile):
    from .io import read_raw

    started = time.perf_counter()
    suffix = args.input.suffix.lower()
    metadata = None
    if suffix in (".npy", ".tif", ".tiff"):
        if suffix == ".npy":
            raw = np.load(args.input, allow_pickle=False)
        else:
            import tifffile

            raw = tifffile.imread(args.input)
        if args.white <= args.black:
            raise ValueError("White level must exceed black level")
        if raw.ndim != 2:
            raise ValueError("Expected single-channel Bayer data")
        raw = (raw.astype(np.float32) - args.black) / (args.white - args.black)
        pattern, wb, matrix, flip = args.pattern, None, None, 0
    else:
        raw, metadata = read_raw(args.input)
        pattern, wb, matrix, flip = (
            metadata.pattern,
            metadata.white_balance,
            metadata.camera_to_srgb,
            metadata.flip,
        )
        if profile and profile.get("raw_metadata"):
            identity = profile["raw_metadata"]
            if identity["camera"] != metadata.camera or identity.get("iso") != metadata.iso:
                raise ValueError("Noise profile camera/ISO differs from this RAW")
    return raw, metadata, pattern, wb, matrix, flip, time.perf_counter() - started
