import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pixelshift_training import remosaic
from prepare_pixelshift_bank import green_disagreement, split_members

from demosaic.cfa import PATTERNS, color_indices


def test_remosaicked_greens_follow_color_row_on_all_bayer_phases():
    colors = torch.stack([color_indices(k) for k in PATTERNS])
    values = torch.tensor([1, 2, 3, 4.0]).reshape(1, 4, 1, 1).expand(4, 4, 8, 8)
    obs, target = remosaic(values, colors)
    for c, sample in zip(colors, obs, strict=True):
        for i in range(4):
            expected = {0: 1, 1: 2 if i // 2 == int(c.argmin()) // 2 else 3, 2: 4}[int(c[i])]
            torch.testing.assert_close(sample[i], torch.full_like(sample[i], expected))
    torch.testing.assert_close(target[:, 1], torch.full_like(target[:, 1], 2.5))


def test_scene_disjointness_and_coherent_green_motion():
    names = [
        "train/train_rggb/pixelshift_13_crop_2.mat",
        "test/test_rggb_1024/pixelshift_13_crop_1.mat",
    ]
    with pytest.raises(ValueError, match="share a source scene"):
        split_members(names)
    green = np.random.default_rng(7891).integers(0, 2000, (32, 48), dtype=np.int16)
    data = np.stack([green] * 4, axis=-1)
    assert green_disagreement(data) == 0
    data[:16, :, 1] += 100
    assert green_disagreement(data) == 0.5
