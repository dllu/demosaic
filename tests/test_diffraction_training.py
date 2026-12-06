import math

import pytest
import torch

from diffraction_training import circular_pupil_blur
from paired_optical_training import optical_pair


def test_diffraction_preserves_flux_position_color_and_unblurred_channel():
    torch.set_num_threads(2)
    image = torch.zeros(1, 3, 116, 122)
    image[..., 53, 63] = 1
    width = torch.tensor([[0.9, 0.6, 0.]])
    result = circular_pupil_blur(image, width)
    torch.testing.assert_close(result.sum((-1, -2)), torch.ones(1, 3), atol=1e-5, rtol=0)
    assert torch.equal(result[:, 2], image[:, 2])
    assert result.min() > -2e-7
    assert (result.flatten(2).argmax(-1) == 53*122+63).all()
    assert result[0, 0, 53, 63] < result[0, 1, 53, 63] < result[0, 2, 53, 63]
    flat = torch.full_like(image, 0.17)
    torch.testing.assert_close(circular_pupil_blur(flat, width), flat, atol=2e-7, rtol=0)


def test_diffraction_matches_circular_pupil_transfer_at_a_native_frequency():
    # Half-pixel source cells contribute their own box MTF. The small tolerance
    # covers the finite spatial support of the simulated pupil response.
    freq = 0.25
    x = torch.arange(256) / 2
    wave = torch.cos(2 * math.pi * freq * x)
    image = wave.view(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()
    width = 0.437 * 1.5
    restored = circular_pupil_blur(image, torch.tensor([[width]]))
    center = slice(64, 192)
    transfer = (restored[0, 0, 16, center] * wave[center]).sum() / wave[center].square().sum()
    u = freq * 1.5
    otf = 2 / math.pi * (math.acos(u) - u * math.sqrt(1-u*u))
    assert float(transfer) == pytest.approx(otf * float(torch.sinc(torch.tensor(freq/2))), abs=0.012)


def test_diffraction_rejects_invalid_width():
    with pytest.raises(ValueError):
        circular_pupil_blur(torch.zeros(1, 3, 48, 48), torch.tensor([[-1., 0., 0.]]))


def test_matched_pupil_families_share_the_scene_but_change_detector_contrast():
    photo = torch.randint(65536, (1, 112, 128, 3), generator=torch.Generator().manual_seed(32))
    def simulate(kind):
        return optical_pair(photo, 48, torch.Generator().manual_seed(43), 0., 0.,
                            shared_psf=True, pupil_model=kind)

    circular, gaussian = simulate("circular"), simulate("matched-gaussian")
    for key in ("sigma", "truth_field", "field", "wb", "matrix", "colors", "sensor_frame"):
        assert torch.equal(circular[key], gaussian[key])
    assert torch.equal(circular["target"][1:], gaussian["target"][1:])
    assert not torch.allclose(circular["detector_expectation"], gaussian["detector_expectation"])
    for batch in (circular, gaussian):
        assert torch.equal(batch["raw"][0], batch["raw"][1])
