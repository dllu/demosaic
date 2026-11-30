import numpy as np
import pytest

from demosaic.io import _normalize_bayer


@pytest.mark.parametrize("shape", [(77, 101), (2401, 3401)])
@pytest.mark.parametrize(
    ("black", "white"),
    [
        ([512] * 4, [16383] * 4),
        ([256, 257, 258, 259], [16300, 16100, 16200, 16000]),
    ],
)
def test_black_subtraction_matches_each_visible_phase(shape, black, white):
    # LibRaw's visible Bayer view can have margins, odd dimensions and sub-black codes.
    h, w = shape
    raw = np.random.default_rng(19).integers(0, 16384, size=(h, w + 7), dtype=np.uint16)
    visible = raw[:, 3 : 3 + w]
    black = np.array(black, np.float32)
    white = np.array(white, np.float32)
    expected = visible.astype(np.float32)
    for i in range(4):
        phase = expected[i // 2 :: 2, i % 2 :: 2]
        phase -= black[i]
        phase /= white[i] - black[i]
    visible.setflags(write=False)
    actual = _normalize_bayer(visible, black, white)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
