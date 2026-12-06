"""Start fresh optimization from a hash-bound, standalone calibrated camera decoder."""

import hashlib
import json
import math

from safetensors import safe_open
from safetensors.torch import load_file

from demosaic.optical_decoder import OpticalDecoder
from demosaic.orientation_output import install_orientation_output


def initialize_decoder(model, path, digest, calibration, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError("The initialization checkpoint digest differs")
    with safe_open(path, framework="pt") as weights:
        metadata = weights.metadata()
    # Match flags that change the inference function even with identical tensor keys.
    optional = (
        "electron_anchors", "sensor_radiometry", "read_likelihood", "spectral_coordinates",
        "optical_conditioning", "optical_output", "native_psf_strength", "psf_support_gain",
        "phase_interpolation", "optical_presence", "adc_projection",
    )
    options = {}
    for name in set(optional).union(calibration, expected):
        value = expected.get(name, calibration.get(name))
        actual = metadata.get(name)
        if name in ("electron_anchors", "sensor_radiometry", "read_likelihood") and actual and value:
            actual, value = json.loads(actual), json.loads(value)
        if name == "read_likelihood" and actual and value and actual.keys() == value.keys():
            # The tail fit uses a scalar root solve. Preserve the parent's exact
            # coefficients across libm implementations when the same fit agrees.
            if all(math.isclose(actual[k], value[k], rel_tol=1e-12) for k in value):
                from demosaic.read_likelihood import ReadLikelihood

                model.read_likelihood = ReadLikelihood(**actual)
                options[name] = metadata[name]
                continue
        if actual != value:
            raise ValueError(f"Decoder initialization changes the {name} calibration")
    device = model.stem.weight.device
    if "optical_decoder" in metadata:
        if metadata["optical_decoder"] != "preactivation":
            raise ValueError("Unknown decoder optical conditioning")
        model.backbone.optical_decoder = OpticalDecoder().to(device)
        options["optical_decoder"] = "preactivation"
    if "orientation_output" in metadata:
        if metadata["orientation_output"] != "decoder":
            raise ValueError("Unknown decoder orientation output")
        install_orientation_output(model)
        options["orientation_output"] = "decoder"
    model.load_state_dict(load_file(path), strict=True)
    return options
