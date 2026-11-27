"""Validate the FEM eigenmode solver against the analytic formula for a
rectangular room.

A simple rectangular box is generated on the fly (no external sample
model required), so its eigenfrequencies can be compared against the
closed-form rigid-wall box mode formula:

    f(nx,ny,nz) = (c/2) * sqrt((nx/Lx)^2 + (ny/Ly)^2 + (nz/Lz)^2)
"""
import itertools
import os

import numpy as np
import pytest
import pyvista as pv

from roommodes.geometry import load_stl_and_mesh
from roommodes.solver import SPEED_OF_SOUND_DEFAULT, solve_eigenmodes

BOX_DIMENSIONS = (4.0, 7.0, 2.9)  # Lx, Ly, Lz in metres


@pytest.fixture(scope="module")
def box_stl_path(tmp_path_factory):
    """Write a simple closed rectangular box to a temporary .stl file."""
    lx, ly, lz = BOX_DIMENSIONS
    box = pv.Box(bounds=(0.0, lx, 0.0, ly, 0.0, lz))
    path = tmp_path_factory.mktemp("models") / "box.stl"
    box.triangulate().save(str(path))
    return os.fspath(path)


def _analytic_box_frequencies(lx, ly, lz, c, n_max=3, count=15):
    freqs = []
    for nx, ny, nz in itertools.product(range(n_max + 1), repeat=3):
        if nx == ny == nz == 0:
            continue
        freqs.append(
            0.5 * c * np.sqrt((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2)
        )
    return np.array(sorted(freqs)[:count])


def test_default_box_matches_analytic_formula(box_stl_path):
    mesh = load_stl_and_mesh(box_stl_path, mesh_size=0.3)
    result = solve_eigenmodes(
        mesh, n_modes=15, f_min_hz=1.0, speed_of_sound=SPEED_OF_SOUND_DEFAULT
    )
    computed = np.array([m.frequency_hz for m in result.modes[:15]])
    analytic = _analytic_box_frequencies(
        *BOX_DIMENSIONS, SPEED_OF_SOUND_DEFAULT, count=15
    )

    assert len(computed) == len(analytic)
    relative_error = np.abs(computed - analytic) / analytic
    # Linear tetrahedra with this mesh density typically match within ~2%.
    assert np.all(relative_error < 0.02), relative_error


def test_f_max_hz_returns_all_modes_in_range(box_stl_path):
    """f_max_hz should return every mode up to that frequency, no more."""
    mesh = load_stl_and_mesh(box_stl_path, mesh_size=0.3)
    f_max = 62.0  # comfortably between the 5th (59.14 Hz) and 6th (64.01 Hz) analytic modes
    result = solve_eigenmodes(
        mesh, n_modes=1, f_min_hz=1.0, f_max_hz=f_max, speed_of_sound=SPEED_OF_SOUND_DEFAULT
    )
    analytic = _analytic_box_frequencies(*BOX_DIMENSIONS, SPEED_OF_SOUND_DEFAULT, count=100)
    expected_count = int(np.sum(analytic <= f_max))

    assert len(result.modes) == expected_count
    assert all(m.frequency_hz <= f_max for m in result.modes)
