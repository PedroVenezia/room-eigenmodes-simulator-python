import numpy as np
import pytest

from roommodes.solver import ModeResult
from roommodes.visualize import SPL_MAX_DB, SPL_MIN_DB, relative_spl_db


def _mode(pressure):
    return ModeResult(
        index=1,
        frequency_hz=100.0,
        eigenvalue=1.0,
        pressure=np.asarray(pressure, dtype=float),
    )


def test_relative_spl_uses_magnitude_and_clamps_to_display_range():
    levels = relative_spl_db(_mode([2.0, -1.0, 0.0]))

    assert levels[0] == pytest.approx(SPL_MAX_DB)
    assert levels[1] == pytest.approx(SPL_MAX_DB - 20 * np.log10(2))
    assert levels[2] == SPL_MIN_DB


def test_relative_spl_for_zero_pressure_stays_at_floor():
    levels = relative_spl_db(_mode([0.0, 0.0]))

    np.testing.assert_array_equal(levels, [SPL_MIN_DB, SPL_MIN_DB])
