"""Select the documented inference graph for a fully specified research checkpoint."""

from pathlib import Path

from fixed_qualitative import sha
from safetensors import safe_open

from demosaic.release_models import checkpoint_path
from demosaic.restore import load_mode


def candidate_mode(path):
    with safe_open(path, framework="pt") as f:
        return (
            "unified"
            if (f.metadata() or {}).get("architecture")
            in (
                "UnifiedPhysicsGAT",
                "FrameUnifiedGAT",
                "SensorNAF",
                "PackedSensorNAF",
                "NativeFrameGAT",
                "CameraStemGAT",
            )
            else "spectral-ca"
        )


def load_candidate(path):
    model, _, options = load_mode(candidate_mode(path), path, sha(path))
    return model, options


def load_fixed_model(receipt, extra_weights):
    """Resolve an unshipped or packaged checkpoint by the digest of its native render."""
    mode, digest = receipt["mode"], receipt["checkpoint_sha256"]
    paths = [
        *extra_weights,
        checkpoint_path(mode),
        *Path("src/demosaic/weights").glob("*.safetensors"),
    ]
    for path in dict.fromkeys(paths):
        if path.is_file() and sha(path) == digest:
            model = load_mode(mode, path, digest)[0]
            intervention = receipt.get("intervention")
            if intervention == "Zero both native spectral bands and their spatial support":
                model.use_spectrum = False
            elif intervention == "Replace the native color cross-spectrum gate":
                model.color_gate = receipt["color_gate"]
            elif intervention is not None:
                raise ValueError(f"Unsupported intervention {intervention!r}")
            return model
    raise ValueError(f"No matching {mode} checkpoint for {digest}")
