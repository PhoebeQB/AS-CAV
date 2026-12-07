"""One-dimensional sinc-DVR labels for a conditional vibrational PES.

The coordinate is expressed in angstrom and the reduced mass in atomic mass
units.  Energies are returned in electronvolt.  This module turns the Kubo
frequency-map label step into an executable first-principles postprocessor;
it does not fit a frequency to experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


EV_PER_J = 1.0 / 1.602176634e-19
ANGSTROM_PER_M = 1.0e10
AMU_KG = 1.66053906660e-27
HBAR_J_S = 1.054571817e-34
EV_TO_CM1 = 8065.54393734921


@dataclass(frozen=True)
class DVRResult:
    """Lowest DVR states and the fundamental transition of one PES scan."""

    energies_eV: np.ndarray
    wavefunctions: np.ndarray
    fundamental_cm1: float
    grid_spacing_A: float
    edge_probability: np.ndarray


def _kinetic_prefactor_eV_A2(reduced_mass_amu: float) -> float:
    mass = float(reduced_mass_amu)
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("reduced_mass_amu must be finite and positive")
    return (
        HBAR_J_S**2
        / (2.0 * mass * AMU_KG)
        * EV_PER_J
        * ANGSTROM_PER_M**2
    )


def solve_conditional_pes_sinc_dvr(
    coordinate_A: Sequence[float],
    potential_eV: Sequence[float],
    *,
    reduced_mass_amu: float,
    state_count: int = 4,
    edge_points: int = 3,
) -> DVRResult:
    """Solve ``-hbar^2/(2 mu) d2/dq2 + V(q)`` on a uniform sinc-DVR grid.

    A converged production label must still be demonstrated by repeating the
    calculation with a wider domain and a finer grid.  ``edge_probability``
    exposes one useful domain diagnostic but is not itself a convergence
    certificate.
    """

    coordinate = np.asarray(coordinate_A, dtype=float)
    potential = np.asarray(potential_eV, dtype=float)
    if coordinate.ndim != 1 or potential.ndim != 1:
        raise ValueError("coordinate_A and potential_eV must be one-dimensional")
    if coordinate.size != potential.size or coordinate.size < 8:
        raise ValueError("DVR requires equal arrays with at least eight grid points")
    if not np.all(np.isfinite(coordinate)) or not np.all(np.isfinite(potential)):
        raise ValueError("DVR inputs contain non-finite values")
    spacing = np.diff(coordinate)
    if np.any(spacing <= 0.0) or not np.allclose(
        spacing, spacing[0], rtol=1.0e-8, atol=1.0e-12
    ):
        raise ValueError("coordinate_A must be a strictly increasing uniform grid")
    count = int(state_count)
    if count < 2 or count >= coordinate.size:
        raise ValueError("state_count must be at least two and smaller than the grid")
    edge = int(edge_points)
    if edge < 1 or 2 * edge >= coordinate.size:
        raise ValueError("edge_points is incompatible with the DVR grid")

    delta = float(spacing[0])
    prefactor = _kinetic_prefactor_eV_A2(float(reduced_mass_amu))
    indices = np.arange(coordinate.size)
    separation = indices[:, None] - indices[None, :]
    kinetic = np.empty((coordinate.size, coordinate.size), dtype=float)
    diagonal = separation == 0
    kinetic[diagonal] = prefactor * np.pi**2 / (3.0 * delta**2)
    off_diagonal = ~diagonal
    kinetic[off_diagonal] = (
        2.0
        * prefactor
        * (-1.0) ** separation[off_diagonal]
        / (delta**2 * separation[off_diagonal] ** 2)
    )
    hamiltonian = kinetic + np.diag(potential)
    energies, wavefunctions = np.linalg.eigh(hamiltonian)
    energies = energies[:count]
    wavefunctions = wavefunctions[:, :count]
    edge_probability = np.sum(
        np.abs(wavefunctions[:edge, :]) ** 2
        + np.abs(wavefunctions[-edge:, :]) ** 2,
        axis=0,
    )
    return DVRResult(
        energies_eV=energies,
        wavefunctions=wavefunctions,
        fundamental_cm1=float((energies[1] - energies[0]) * EV_TO_CM1),
        grid_spacing_A=delta,
        edge_probability=edge_probability,
    )


def dvr_fundamental_convergence(
    calculations: Sequence[DVRResult], *, tolerance_cm1: float
) -> dict[str, object]:
    """Check consecutive grid/domain estimates against a declared tolerance."""

    tolerance = float(tolerance_cm1)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance_cm1 must be finite and positive")
    values = np.asarray([item.fundamental_cm1 for item in calculations], dtype=float)
    if values.size < 2:
        raise ValueError("DVR convergence requires at least two calculations")
    differences = np.abs(np.diff(values))
    return {
        "accepted": bool(differences[-1] <= tolerance),
        "fundamental_cm1": float(values[-1]),
        "successive_differences_cm1": differences.tolist(),
        "tolerance_cm1": tolerance,
        "calculation_count": int(values.size),
    }


__all__ = [
    "DVRResult",
    "EV_TO_CM1",
    "dvr_fundamental_convergence",
    "solve_conditional_pes_sinc_dvr",
]
