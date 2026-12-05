"""Select the documented inference graph for a fully specified research checkpoint."""

from fixed_qualitative import sha
from safetensors import safe_open

from demosaic.restore import load_mode


def candidate_mode(path):
    with safe_open(path, framework="pt") as f:
        return (
            "unified"
            if (f.metadata() or {}).get("architecture") in ("UnifiedPhysicsGAT", "FrameUnifiedGAT", "SensorNAF", "PackedSensorNAF")
            else "spectral-ca"
        )


def load_candidate(path):
    model, _, options = load_mode(candidate_mode(path), path, sha(path))
    return model, options
