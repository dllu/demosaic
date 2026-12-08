"""Sample rare, measured dark-site deviations on simulated training exposures."""

import torch

from demosaic.cfa import mosaic


def fit_read_likelihood(calibration):
    """Fit the scale and prior to the measured negative tail of the training bank."""
    from scipy.optimize import brentq
    from scipy.special import ndtr

    from demosaic.read_likelihood import ReadLikelihood

    side = calibration["negative"]
    quantiles = side["quantiles"]
    level, median = quantiles[0], quantiles[len(quantiles) // 2]
    scale = brentq(lambda s: ndtr(-median / s) / ndtr(-level / s) - 0.5, 1, 100)
    return ReadLikelihood(prior=float(side["probability"] / ndtr(-level / scale)), scale=scale)


class SensorTailCalibration:
    def __init__(self, calibration, device):
        sides = [calibration[k] for k in ("negative", "positive")]
        self.rates = [float(v["probability"]) for v in sides]
        self.quantiles = torch.as_tensor(
            [v["quantiles"] for v in sides], dtype=torch.float32, device=device
        )
        if (
            self.quantiles.ndim != 2
            or self.quantiles.shape[1] < 2
            or min(self.rates) <= 0
            or sum(self.rates) >= 1
            or not self.quantiles.isfinite().all()
            or (self.quantiles[:, 1:] < self.quantiles[:, :-1]).any()
            or self.quantiles.min() < 5
        ):
            raise ValueError("Invalid signed dark-site tail distribution")

    def apply(self, batch, generator, *, negative_only=False):
        domain = batch["domain"]
        if batch.get("optical_pair"):
            mean = batch["detector_expectation"]
            states = 2
        elif domain == "factorial":
            mean = batch["detector_expectation"]
            states = 4
        elif domain in ("photo", "native", "flat"):
            mean = mosaic(batch["target"], batch["colors"])
            states = 1
        else:
            return
        packed = batch["raw"]
        adjacent_reads = batch.get("paired_read", False)
        shape = (len(packed) // (2 if adjacent_reads else states), *packed.shape[1:])
        # The optional tail draw must leave the baseline exposure, ADC and loss RNG intact.
        separate = torch.Generator(device=packed.device).manual_seed(
            generator.initial_seed() ^ 0x51A7C
        )
        uniform = torch.rand(shape, device=packed.device, generator=separate)
        pneg, ppos = self.rates
        negative = uniform < pneg
        phase = torch.where(negative, uniform / pneg, (uniform - pneg) / ppos).clamp(0, 1)
        pos = phase * (self.quantiles.shape[1] - 1)
        lo = pos.long().clamp_max(self.quantiles.shape[1] - 2)
        side = (~negative).long()
        units = torch.lerp(self.quantiles[side, lo], self.quantiles[side, lo + 1], pos - lo)
        units = torch.where(negative, -units, units)
        # The same site and signed quantile in related acquisitions preserve unchanged
        # observations exactly. The marginal deviation scales with the local signal.
        active = negative if negative_only else uniform < pneg + ppos
        if adjacent_reads:
            active = active.repeat_interleave(2, 0)
            units = units.repeat_interleave(2, 0)
        else:
            active = active.repeat(states, 1, 1, 1)
            units = units.repeat(states, 1, 1, 1)
        shot = batch["shot"].reshape(-1, 1, 1, 1)
        read = batch["read"].reshape(-1, 1, 1, 1)
        variance = shot * mean.clamp_min(0) + read
        use = active & (variance > 0) & (mean > 0) & (mean < 0.08)
        sample = mean + variance.sqrt() * units
        batch["raw"] = torch.where(use, sample.clamp(-0.03, 1), packed)
