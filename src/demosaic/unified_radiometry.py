"""Noise-only exposure coordinates shared by native sensor backbones."""

import torch


class SensorRadiometry:
    def set_radiometry(self, knots):
        device = self.stem.weight.device
        table = torch.as_tensor(knots, dtype=torch.float32, device=device)
        if (
            table.ndim != 2
            or table.shape[1] != 3
            or len(table) < 2
            or not torch.isfinite(table).all()
            or not (table[1:, 0] > table[:-1, 0]).all()
            or table[0, 0] != 0
            or not (table[:, 2] > 0).all()
        ):
            raise ValueError("Invalid noise, black, span calibration")
        self.radiometry = table.contiguous()

    def photometric_coordinates(self, noise):
        n = noise.flatten()
        table = self.radiometry
        ix = torch.searchsorted(table[:, 0].contiguous(), n).clamp(1, len(table) - 1)
        low, high = table[ix - 1], table[ix]
        weight = ((n - low[:, 0]) / (high[:, 0] - low[:, 0])).clamp(0, 1)
        values = torch.lerp(low[:, 1:], high[:, 1:], weight[:, None])
        black, width = values.T[:, :, None, None, None]
        return black, torch.maximum(width, 8 * noise).clamp_min(0.001)

    def set_electron_anchors(self, profiles):
        """Bind the gain and input-referred read noise of the calibration exposures."""
        table = self.stem.weight.new_tensor(profiles, dtype=torch.float32)
        if (
            table.ndim != 2
            or table.shape[1] != 2
            or len(table) < 2
            or not torch.isfinite(table).all()
            or not (table > 0).all()
            or not (table[1:, 0] > table[:-1, 0]).all()
        ):
            raise ValueError("Expected increasing positive shot gains and positive read variances")
        shot, read = table.T
        self.electron_anchors = torch.stack((shot.log(), read.sqrt() / shot), dim=1)

    def exposure_coordinates(self, shot, read, noise):
        """Transport the calibration's signed square-root origin to this detector's read pedestal."""
        if self.electron_anchors is None:
            return self.photometric_coordinates(noise)
        gain = torch.where(shot > 0, shot, 1)
        axis, electrons = self.electron_anchors.T
        x = gain.flatten().log()
        hi = torch.searchsorted(axis.contiguous(), x).clamp(1, len(axis) - 1)
        lo = hi - 1
        mix = ((x - axis[lo]) / (axis[hi] - axis[lo])).clamp(0, 1)
        ref = torch.lerp(electrons[lo], electrons[hi], mix).reshape_as(gain)
        reference_noise = self.noise_scale(shot, torch.where(shot > 0, (shot * ref).square(), read))
        black, span = self.photometric_coordinates(reference_noise)
        # In units of stabilized noise the centered GAT has origin
        # -2 sqrt(b/a² + 3/8). The detector samples, physical inverse and
        # reported electronic noise still use the exposure's actual (a,b).
        origin = (read / gain.square() + 0.375).sqrt()
        offset = 2 * noise * (origin - (ref.square() + 0.375).sqrt())
        ratio = noise / reference_noise.clamp_min(torch.finfo(noise.dtype).tiny)
        return torch.where(shot > 0, black * ratio - offset, black), torch.where(
            shot > 0, span * ratio, span
        )
