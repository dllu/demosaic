"""Generate single-exposure Bayer observations from registered, co-sited Sony sensor measurements."""

import json

import torch

from demosaic.cfa import PATTERNS, color_indices, mosaic
from naf_sensor_training import TrainingBank, native_labels
from prepare_pixelshift_bank import ARCHIVE, REVISION
from unified_training_data import PROFILES


class PixelShiftBank(TrainingBank):
    def __init__(self, path):
        super().__init__(path)
        index = json.loads((self.path / "index.json").read_text())
        if (index["archive_sha256"], index["revision"], index["split"]) != (
            ARCHIVE,
            REVISION,
            "train",
        ):
            raise ValueError("Expected the admitted training split of PixelShift200")
        if {s["scene"] for s in self.entries} & {5, 10, 13, 49, 98}:
            raise ValueError("Evaluation scene in the training bank")
        self.wb = torch.tensor(index["wb"], dtype=torch.float32, device="cuda")
        self.matrix = torch.tensor(index["matrix"], dtype=torch.float32, device="cuda")

    def observation(self, count, size, gen, rng):
        # Each physical shard is one capture. Mix captures across accumulation
        # and cycle the full set without camping on one scene for 32 updates.
        groups = (count // 2, count - count // 2)
        samples = torch.cat(
            [
                self.batch(32 * int(rng.integers(len(self.entries))), n, rng)["sites"]
                for n in groups
                if n
            ]
        )
        y, x = (int(rng.integers(v - size + 1)) for v in samples.shape[1:3])
        samples = samples[:, y : y + size, x : x + size].rot90(int(rng.integers(4)), (1, 2))
        if rng.integers(2):
            samples = samples.flip((2,))
        colors = torch.stack([color_indices(k, device=samples.device) for k in PATTERNS])
        colors = colors[torch.randint(4, (count,), device=samples.device, generator=gen)]
        shot, read = PROFILES[int(rng.integers(len(PROFILES)))]
        gain = (
            torch.empty(count, 1, 1, 1, device=samples.device)
            .uniform_(-2, 1.5, generator=gen)
            .exp2()
        )
        sites = samples.permute(0, 3, 1, 2).float() * gain / 16383
        raw, target = remosaic(sites, colors)
        noisy = torch.poisson(raw / shot, generator=gen) * shot if shot else raw
        noisy = noisy + torch.randn(noisy.shape, device=raw.device, generator=gen) * read**0.5
        return native_labels(
            noisy.clamp(-0.03, 1),
            colors,
            target,
            self.wb.expand(count, -1),
            self.matrix.expand(count, -1, -1),
            raw.new_full((count,), shot),
            raw.new_full((count,), read),
            "pixelshift",
        )


def remosaic(sites, colors):
    """Use the green exposure sharing a row with R or B at that Bayer location."""
    red, gr, gb, blue = sites.unbind(1)
    target = torch.stack((red, (gr + gb) * 0.5, blue), 1)
    samples = mosaic(target, colors)
    red_row = colors.argmin(1)[:, None] // 2
    phase_row = torch.arange(4, device=sites.device)[None] // 2
    green = torch.where(
        (phase_row == red_row)[:, :, None, None],
        torch.nn.functional.pixel_unshuffle(gr[:, None], 2),
        torch.nn.functional.pixel_unshuffle(gb[:, None], 2),
    )
    return torch.where((colors == 1)[:, :, None, None], green, samples), target
