"""Finite-element acoustic eigenvalue (room mode) solver.

Solves the rigid-wall Helmholtz eigenvalue problem for the acoustic
pressure field p(x, y, z) inside a closed room:

    nabla^2 p + k^2 p = 0      in the room volume
    dp/dn = 0                  on every wall (rigid, lossless boundary)

which is exactly the model used for "room eigenmodes" / normal modes in
room acoustics. In weak (FEM) form this becomes the generalized
eigenvalue problem

    K p = k^2 M p

where K is the stiffness (Laplacian) matrix and M is the mass matrix
assembled with linear tetrahedral elements. The rigid-wall condition is
the natural boundary condition of this formulation, so no explicit
boundary treatment is required.

The trivial eigenvalue k^2 = 0 (uniform pressure, f = 0 Hz) is always
present and is discarded; physical modes start from the first strictly
positive eigenvalue.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh
from skfem import Basis, BilinearForm, ElementTetP1, MeshTet
from skfem.helpers import dot, grad

from .geometry import VolumeMesh

SPEED_OF_SOUND_DEFAULT = 343.0  # m/s, dry air at ~20 C


@dataclass
class ModeResult:
    """A single computed room mode."""

    index: int
    frequency_hz: float
    eigenvalue: float
    pressure: np.ndarray  # nodal pressure values, one per mesh node


@dataclass
class SolveResult:
    mesh: VolumeMesh
    modes: list[ModeResult]
    speed_of_sound: float


@BilinearForm
def _laplace(u, v, _w):
    return dot(grad(u), grad(v))


@BilinearForm
def _mass(u, v, _w):
    return u * v


def solve_eigenmodes(
    mesh: VolumeMesh,
    n_modes: int = 20,
    f_min_hz: float = 20.0,
    f_max_hz: float | None = None,
    speed_of_sound: float = SPEED_OF_SOUND_DEFAULT,
    max_modes_cap: int = 2000,
) -> SolveResult:
    """Compute the acoustic eigenmodes of a room volume mesh.

    Args:
        mesh: tetrahedral volume mesh of the room.
        n_modes: minimum number of modes to return when f_max_hz is not
            given. When f_max_hz is given, this acts as a lower bound
            on how many modes are returned (useful to still get a few
            modes even if f_max_hz is set too low).
        f_min_hz: modes below this frequency are discarded (the
            trivial 0 Hz mode is always discarded regardless of this
            value).
        f_max_hz: if given, every mode whose frequency is at or below
            this value is returned (i.e. "all modes up to X Hz"),
            instead of a fixed count. The eigensolver is re-run with an
            increasing number of requested eigenpairs until the highest
            computed frequency exceeds f_max_hz, or until
            max_modes_cap is reached.
        speed_of_sound: speed of sound in air, m/s.
        max_modes_cap: hard safety limit on the number of eigenpairs
            requested from the sparse eigensolver, to bound computation
            time regardless of f_max_hz.

    Returns:
        A SolveResult with the modes sorted by ascending frequency.
    """
    skfem_mesh = MeshTet(mesh.points.T, mesh.tets.T)
    basis = Basis(skfem_mesh, ElementTetP1())

    K = _laplace.assemble(basis)
    M = _mass.assemble(basis)
    hard_cap = min(max_modes_cap, K.shape[0] - 2)

    # Request a few extra modes to be able to discard the trivial 0 Hz
    # mode and any modes below f_min_hz while still returning n_modes.
    k_request = min(max(n_modes + 6, 30), hard_cap)

    while True:
        eigvals, eigvecs = eigsh(K, k=k_request, M=M, sigma=1e-8, which="LM")
        order = np.argsort(eigvals)
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        highest_freq = speed_of_sound * np.sqrt(max(eigvals[-1], 0.0)) / (2.0 * np.pi)
        reached_cap = k_request >= hard_cap
        if f_max_hz is None or highest_freq > f_max_hz or reached_cap:
            break
        k_request = min(k_request * 2, hard_cap)

    modes: list[ModeResult] = []
    for i, val in enumerate(eigvals):
        if val <= 1e-8:
            continue  # trivial uniform-pressure mode (f = 0 Hz)
        freq = speed_of_sound * np.sqrt(val) / (2.0 * np.pi)
        if freq < f_min_hz:
            continue
        if f_max_hz is not None and freq > f_max_hz and len(modes) >= n_modes:
            break
        modes.append(
            ModeResult(
                index=len(modes) + 1,
                frequency_hz=float(freq),
                eigenvalue=float(val),
                pressure=eigvecs[:, i],
            )
        )
        if f_max_hz is None and len(modes) >= n_modes:
            break

    return SolveResult(mesh=mesh, modes=modes, speed_of_sound=speed_of_sound)


def schroeder_frequency(
    volume_m3: float, rt60_mid_s: float, speed_of_sound: float = SPEED_OF_SOUND_DEFAULT
) -> float:
    """Schroeder cutoff frequency estimate.

    f_s = 2000 * sqrt(T60 / V)  (metric form, T60 in seconds, V in m^3)
    """
    return 2000.0 * np.sqrt(rt60_mid_s / volume_m3)
