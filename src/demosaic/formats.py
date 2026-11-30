"""Supported Bayer layouts and neural compute formats, available before loading Torch."""

PATTERNS = {"RGGB": (0, 1, 1, 2), "BGGR": (2, 1, 1, 0), "GRBG": (1, 0, 2, 1), "GBRG": (1, 2, 0, 1)}
COMPUTE_DTYPES = ("bfloat16", "float16", "float32")
REFINEMENT_DTYPES = ("float32", "float16")


def bayer_phases(pattern):
    try:
        return PATTERNS[pattern.upper()]
    except KeyError:
        raise ValueError(
            f"Unsupported CFA {pattern!r}; expected one of {tuple(PATTERNS)}"
        ) from None
