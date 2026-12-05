import sys
from pathlib import Path

import torch

from demosaic.unified_gat import signed_gat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from unified_factorial_training import coherent_loss, factorial_materials
from unified_frame_training import calibrate_adc


def test_factorial_detector_states_have_shared_optics_and_independent_noise():
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(8920)
    scene = torch.randint(0, 65535, (2, 128, 128, 3), generator=g, dtype=torch.int32)
    b = factorial_materials(scene, 112, g, (0.00045, 4e-7))
    calibrate_adc(b, g, states=4)
    for key in (
        "wb",
        "matrix",
        "colors",
        "sigma",
        "saturation_cutoff",
        "sensor_frame",
        "truth_field",
    ):
        values = b[key].chunk(4)
        for other in values[1:]:
            torch.testing.assert_close(other, values[0], rtol=0, atol=0)
    means = b["detector_expectation"].chunk(4)
    raw = b["raw"].chunk(4)
    outside = means[0] == means[3]
    assert outside.sum() > 512
    assert (raw[0][outside] != raw[3][outside]).float().mean() > 0.5
    gt = signed_gat(b["target"], b["shot"], b["read"])
    assert coherent_loss(gt, b) < 1e-6
    # Substitute the two-family restoration for the blank and both single-direction exposures.
    wrong = gt.chunk(4)[3].repeat(4, 1, 1, 1).requires_grad_()
    loss = coherent_loss(wrong, b)
    assert loss > 0.001
    loss.backward()
    assert wrong.grad.isfinite().all() and wrong.grad.abs().max() > 0
