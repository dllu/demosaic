"""Estimate probabilities of red shift, blue shift and blur from a single lens-encoder pass."""

import torch
from torch import nn
from torch.nn import functional as F


class OpticalPresence(nn.Module):
    def __init__(self, calibration):
        super().__init__()
        if calibration["layout"] != "lens64-optics9-v1":
            raise ValueError("Unknown optical presence calibration")
        for name, shape in (("mean", (73,)), ("scale", (73,)), ("weights", (74, 3))):
            x = torch.tensor(calibration[name], dtype=torch.float32)
            if x.shape != shape or not x.isfinite().all() or (name == "scale" and (x <= 0).any()):
                raise ValueError(f"Invalid optical presence {name}")
            self.register_buffer(name, x, persistent=False)

    def forward(self, hidden, field, blur, evidence, noise):
        with torch.autocast(field.device.type, enabled=False):
            visible = F.interpolate(evidence.float(), size=field.shape[-2:], mode="nearest")
            mass = visible.sum((-2, -1)).clamp_min(1)
            center = (field * visible).sum((-2, -1)) / mass
            variance = (field.square() * visible).sum((-2, -1)) / mass - center.square()
            magnitude = center.reshape(-1, 2, 2).norm(dim=2)
            scatter = variance.clamp_min(0).reshape(-1, 2, 2).sum(2).sqrt()
            physical = torch.cat(
                (
                    magnitude,
                    scatter,
                    blur.mean((-2, -1)),
                    visible.mean((-2, -1)),
                    noise.reshape(-1, 1).expand(len(hidden), -1),
                ),
                dim=1,
            )
            units = physical.new_tensor([10, 10, 10, 10, 5, 5, 5, 1, 50])
            features = torch.cat((hidden, torch.log1p(physical.clamp_min(0) * units)), dim=1)
            logits = ((features - self.mean) / self.scale) @ self.weights[:-1] + self.weights[-1]
            return logits.sigmoid()[:, :, None, None]
