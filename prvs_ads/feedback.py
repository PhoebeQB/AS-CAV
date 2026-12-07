"""Mean-field propagation in a fixed vibrational basis with canonical environmental R, P.
Energies in eV, time in fs, positions in angstrom, momenta in eV fs/angstrom.
"""
from dataclasses import dataclass
from typing import Callable
import numpy as np

HBAR_EV_FS = 0.6582119569


def _finite(value, name):
    a = np.asarray(value)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite')
    return a


def _hermitian(matrix, name, tolerance=1e-10):
    a = _finite(matrix, name)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f'{name} must be square')
    if np.max(np.abs(a-a.conj().T)) > tolerance:
        raise ValueError(f'{name} must be Hermitian; no silent symmetrization')
    return a


def physical_density(rho, tolerance=1e-10):
    """Reject optical response sources: require a PSD, unit-trace density."""
    rho = _hermitian(np.asarray(rho, dtype=np.complex128), 'physical density')
    if abs(np.trace(rho)-1.) > tolerance:
        raise ValueError('Physical density must have trace one; response sources are not densities')
    if np.linalg.eigvalsh(rho).min() < -tolerance:
        raise ValueError('Physical density must be positive semidefinite')
    return rho.copy()


@dataclass(frozen=True)
class ModelContract:
    source_identity: str
    quantum_basis_identity: str
    environment_energy_scope: str = 'fast-excluded'
    quantum_basis_kind: str = 'fixed-orthonormal'
    momentum_kind: str = 'canonical'
    derivatives_include_all_canonical_terms: bool = False

    def validate(self):
        if not self.source_identity or not self.quantum_basis_identity:
            raise ValueError('Bind the model and quantum basis before feedback')
        if self.environment_energy_scope != 'fast-excluded':
            raise ValueError('Do not add quantum forces on top of a full-classical-fast PES')
        if self.quantum_basis_kind != 'fixed-orthonormal':
            raise ValueError('Coordinate-dependent bases require explicit connection/derivative treatment')
        if self.momentum_kind != 'canonical':
            raise ValueError('Moving-frame velocities cannot be relabelled as canonical momenta')
        if not self.derivatives_include_all_canonical_terms:
            raise ValueError('Complete canonical H and R/P derivatives are required')


@dataclass(frozen=True)
class CanonicalState:
    R_A: np.ndarray
    P_eV_fs_A: np.ndarray
    rho: np.ndarray
    time_fs: float = 0.
    step: int = 0

    def validated(self):
        r = _finite(self.R_A, 'R').astype(float)
        p = _finite(self.P_eV_fs_A, 'P').astype(float)
        if r.ndim != 1 or p.shape != r.shape or not len(r):
            raise ValueError('R and canonical P must be matching nonempty vectors')
        if not np.isfinite(self.time_fs) or self.step < 0:
            raise ValueError('Invalid state time/step')
        return CanonicalState(r.copy(), p.copy(), physical_density(self.rho), float(self.time_fs), int(self.step))


@dataclass(frozen=True)
class HamiltonianEvaluation:
    environment_energy_eV: float
    d_environment_dR_eV_A: np.ndarray
    d_environment_dP_A_fs: np.ndarray
    H_fast_eV: np.ndarray
    d_H_fast_dR_eV_A: np.ndarray
    d_H_fast_dP_A_fs: np.ndarray

    def validate(self, coordinates, levels):
        if not np.isfinite(self.environment_energy_eV):
            raise ValueError('Environment energy must be finite')
        h = _hermitian(self.H_fast_eV, 'H_fast')
        if h.shape != (levels, levels):
            raise ValueError('Quantum dimension changed')
        for name in ('d_environment_dR_eV_A', 'd_environment_dP_A_fs'):
            if _finite(getattr(self, name), name).shape != (coordinates,):
                raise ValueError('Environment derivative shape mismatch')
        for name in ('d_H_fast_dR_eV_A', 'd_H_fast_dP_A_fs'):
            x = _finite(getattr(self, name), name)
            if x.shape != (coordinates, levels, levels):
                raise ValueError('Quantum derivative shape mismatch')
            for a in x:
                _hermitian(a, name)
        return self


def expectation(rho, operators):
    result = np.einsum('ij,...ji->...', rho, operators)
    if np.max(np.abs(np.imag(result))) > 1e-9:
        raise ArithmeticError('Hermitian expectation has an unexpected imaginary part')
    return np.real(result)


def energy(state, value):
    return float(value.environment_energy_eV + expectation(state.rho, value.H_fast_eV))


def unitary_density(rho, H_eV, dt_fs, hbar_eV_fs=HBAR_EV_FS):
    """Exact frozen-H density update; a constant scalar phase cancels exactly."""
    eigen, vectors = np.linalg.eigh(_hermitian(H_eV, 'H for propagation'))
    phases = np.exp(-1j*dt_fs*(eigen-eigen[0])/hbar_eV_fs)
    u = (vectors*phases) @ vectors.conj().T
    return u @ rho @ u.conj().T, u


class MeanFieldStepper:
    """Symmetric implicit midpoint with unitary density update at midpoint H.

    Rdot = d_P Eenv + Tr(rho d_P Hfast)
    Pdot = -d_R Eenv - Tr(rho d_R Hfast).
    Complete P derivatives retain momentum/connection contributions. A midpoint
    fixed-point failure raises without changing the input state or the timestep.
    Exact total-energy conservation is not claimed for general nonlinear H.
    """
    def __init__(self, provider: Callable, contract: ModelContract,
                 max_iterations=60,
                 R_tolerance_A=1e-11, P_tolerance_eV_fs_A=1e-11,
                 hbar_eV_fs=HBAR_EV_FS,return_propagator=False):
        contract.validate()
        self.provider = provider
        self.contract = contract
        self.max_iterations = int(max_iterations)
        self.rtol = float(R_tolerance_A)
        self.ptol = float(P_tolerance_eV_fs_A)
        self.hbar_eV_fs=float(hbar_eV_fs)
        self.return_propagator=bool(return_propagator)
        if self.hbar_eV_fs<=0:raise ValueError('Positive consistent hbar required')
        if self.max_iterations < 1 or min(self.rtol, self.ptol) <= 0:
            raise ValueError('Positive finite solver bounds required')

    def _evaluate(self, r, p, levels):
        return self.provider(r.copy(), p.copy()).validate(len(r), levels)

    def step(self, state, dt_fs):
        s = state.validated()
        if not np.isfinite(dt_fs) or dt_fs == 0:
            raise ValueError('A finite nonzero timestep is required')
        n = len(s.rho)
        initial = self._evaluate(s.R_A, s.P_eV_fs_A, n)
        r, p = s.R_A.copy(), s.P_eV_fs_A.copy()
        for iteration in range(1, self.max_iterations+1):
            value = self._evaluate((s.R_A+r)/2, (s.P_eV_fs_A+p)/2, n)
            # Global energy shift cancels from the density, without deleting its
            # derivatives from environment forces or its physical energy value.
            rho, u = unitary_density(s.rho, value.H_fast_eV, dt_fs,self.hbar_eV_fs)
            midpoint_rho = (s.rho+rho)/2
            velocity = np.asarray(value.d_environment_dP_A_fs) + expectation(midpoint_rho, value.d_H_fast_dP_A_fs)
            force = -np.asarray(value.d_environment_dR_eV_A) - expectation(midpoint_rho, value.d_H_fast_dR_eV_A)
            rn = s.R_A + dt_fs*velocity
            pn = s.P_eV_fs_A + dt_fs*force
            r_error = float(np.max(np.abs(rn-r)))
            p_error = float(np.max(np.abs(pn-p)))
            if r_error <= self.rtol and p_error <= self.ptol:
                result = CanonicalState(rn, pn, physical_density(rho), s.time_fs+dt_fs, s.step+1)
                final = self._evaluate(rn, pn, n)
                diagnostics = dict(iterations=iteration,midpoint_R_residual_A=r_error,
                    midpoint_P_residual_eV_fs_A=p_error,energy_before_eV=energy(s, initial),
                    energy_after_eV=energy(result, final),energy_change_eV=energy(result, final)-energy(s, initial),
                    density_eigenvalues=np.linalg.eigvalsh(rho).tolist(),
                    unitary_error=float(np.max(np.abs(u.conj().T@u-np.eye(n)))))
                if self.return_propagator:diagnostics['propagation_unitary']=u
                return result, diagnostics
            r, p = rn, pn
        raise ArithmeticError('Bounded midpoint iteration failed; input unchanged, no automatic timestep/physics change')


def signed_feedback(stepper, prepared, kick, readout, epsilon, dt_fs, steps):
    """Propagate physical positive/negative pulse branches on their own environments.

    kick(state, signed_strength) returns a CanonicalState with any required
    impulsive momentum change. readout(state) returns the real lab observable.
    The returned derivative is per unit kick strength, as defined by the caller.
    """
    if not np.isfinite(epsilon) or epsilon <= 0 or dt_fs <= 0 or steps < 1:
        raise ValueError("Positive pulse, observation timestep and step count required")
    plus = kick(prepared.validated(), epsilon).validated()
    minus = kick(prepared.validated(), -epsilon).validated()
    def difference():
        values = np.asarray(readout(plus)) - np.asarray(readout(minus))
        if not np.isfinite(values).all() or np.max(np.abs(values.imag)) > 1e-10:
            raise ValueError("Expected a finite, real expectation for each branch")
        return values.real / (2 * epsilon)
    signals = [difference()]
    for _ in range(steps):
        plus, _ = stepper.step(plus, dt_fs)
        minus, _ = stepper.step(minus, dt_fs)
        signals.append(difference())
    return np.arange(steps+1)*dt_fs, np.asarray(signals)
