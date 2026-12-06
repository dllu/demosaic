import numpy as np
import pytest

from score_cab_green_phases import score_fold


@pytest.mark.parametrize("phases", [((0, 1), (1, 0)), ((1, 0), (0, 1))])
def test_opposite_green_restores_shift_in_native_units_and_preserves_modulation(phases):
    directions = [(0.1171875, 0.07421875), (-0.08984375, 0.0703125)]
    y, x = np.indices((160, 160))
    shift = [0.65, -0.30]

    def wave(dx, dy):
        return sum(np.cos(2 * np.pi * (f * (x - dx) + g * (y - dy))) for f, g in directions)

    reference = 0.1 + 0.009 * wave(0, 0)
    exposed = 0.07 + 0.0063 * wave(*shift)
    attenuated = 0.07 + 0.00315 * wave(*shift)
    result, windows = score_fold(
        {"observed": exposed, "half": attenuated},
        reference,
        *phases,
        directions,
        {"shot": 0.0, "read": 0.0},
        np.random.default_rng(42),
        4,
    )
    np.testing.assert_allclose(result["shift_sensor_px"], shift, atol=0.025)
    np.testing.assert_allclose(result["contrast"]["observed"], 100, atol=0.12)
    np.testing.assert_allclose(result["contrast"]["half"], 50, atol=0.1)
    assert result["conditional_sensor_noise_interval"]["upper"] == result["contrast"]["observed"]
    assert len(windows) == 16
