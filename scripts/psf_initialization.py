"""Initialize existing blur-conditioning weights before full-model training resumes."""

import torch
from safetensors import safe_open


@torch.no_grad()
def initialize_psf_channels(net, ema, optimizer, path, branch_sha256):
    layers = (
        "backbone.optical_conditioning.half_scale",
        "backbone.optical_conditioning.quarter_scale",
    )
    with safe_open(path, framework="pt") as file:
        if file.metadata()["parent_state_sha256"] != branch_sha256:
            raise ValueError("PSF coefficients belong to a different training state")
        if set(file.keys()) != {
            f"{layer}.{kind}" for layer in layers for kind in ("initial", "fitted")
        }:
            raise ValueError("Expected the original and calibrated PSF columns at both scales")
        updates = []
        for layer in layers:
            raw = net.get_submodule(layer).weight
            average = ema.get_submodule(layer).weight
            initial = file.get_tensor(layer + ".initial")
            fitted = file.get_tensor(layer + ".fitted")
            if (
                raw.shape != average.shape
                or raw.shape[1] != 9
                or initial.shape != average[:, 6:].shape
                or fitted.shape != initial.shape
                or initial.dtype != torch.float16
                or fitted.dtype != torch.float16
                or not torch.equal(average[:, 6:].half().cpu(), initial)
                or not fitted.isfinite().all()
            ):
                raise ValueError(f"Incompatible PSF initialization for {layer}")
            # Preserve the model-to-EMA offset and the parent's sub-FP16 precision.
            delta = (fitted.float() - initial.float()).to(raw)
            updates.append((raw, average, delta))
    for raw, average, delta in updates:
        raw[:, 6:].add_(delta)
        average[:, 6:].add_(delta)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in optimizer.state[raw]:
                optimizer.state[raw][key][:, 6:].zero_()
