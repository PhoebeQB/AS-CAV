"""Quantum and optical operations in a fixed orthonormal vibrational basis."""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import ZoomFFT
from scipy.ndimage import gaussian_filter1d

KB = 8.617333262145e-5   # eV/K
HBAR = .6582119569      # eV fs
C = 2.99792458e-5       # cm/fs


def transferred_potential(interface, gas_reference, gas_baseline):
    """Evaluate on matching intramolecular geometries; all energies in eV."""
    a, b, c = (np.asarray(s, float) for s in (interface, gas_reference, gas_baseline))
    if b.shape != c.shape or not all(np.isfinite(v).all() for v in (a, b, c)):
        raise ValueError("Supply finite gas energies on identical coordinates")
    if not b.ndim or a.shape[-b.ndim:] != b.shape:
        raise ValueError("Final interface axes must match the gas coordinate grid")
    return a + (b - c)


def duration(time):
    t = np.asarray(time, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or t[0] != 0:
        raise ValueError("Time must be finite and start at zero")
    dt = t[1]
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-9, atol=1e-10):
        raise ValueError("Time grid must be uniform and strictly increasing")
    return dt


def field(time, response, axis):
    """Trapezoidal causal transform in fs with exp(-i omega t) and a half Hann."""
    dt = duration(time)
    y = np.asarray(response)
    nu = np.asarray(axis, float)
    if y.shape[0] != len(time) or not np.isfinite(y).all():
        raise ValueError("Time and signed response must match")
    if (len(nu) < 2 or not np.isfinite(nu).all() or not 0 <= nu[0] < nu[-1] < .5/(dt*C)
            or not np.allclose(np.diff(nu), nu[1]-nu[0])):
        raise ValueError("Use an increasing uniform wavenumber grid below Nyquist")
    w = .5 * (1. + np.cos(np.pi * time / time[-1]))
    w[[0, -1]] *= .5 * dt
    w[1:-1] *= dt
    z = ZoomFFT(len(time), nu[[0,-1]], len(nu), fs=1/(C*dt), endpoint=True)
    return z(y*w.reshape((-1,)+(1,)*(y.ndim-1)), axis=0)


def band_peak(x, y, lo, hi):
    ix = np.flatnonzero((x >= lo) & (x <= hi))
    if len(ix) < 3:
        raise ValueError(f"Insufficient samples in band {lo} to {hi}")
    k = ix[np.argmax(y[ix])]
    if k in (ix[0], ix[-1]) or y[k] <= 0:
        return None
    left, middle, right = y[k-1:k+2]
    return float(x[k]+.5*(x[1]-x[0])*(left-right)/(left+right-2*middle))


def observable(chi, nu, kind, fwhm=0.):
    if kind == 'infrared':
        y = -nu*chi.imag
    elif kind == 'sfg':
        y = abs(chi)**2
    else:
        raise ValueError("observable must be sfg or infrared")
    if not np.isfinite(fwhm) or fwhm < 0:
        raise ValueError("Gaussian FWHM must be nonnegative")
    if fwhm:
        y = gaussian_filter1d(y, fwhm/(np.sqrt(8*np.log(2))*(nu[1]-nu[0])), mode="nearest")
    return y


def hermitian(label, matrix):
    x = np.asarray(matrix)
    if x.ndim < 2 or x.shape[-1] != x.shape[-2] or not np.isfinite(x).all() or not np.allclose(
            x, x.conj().swapaxes(-1,-2), rtol=0, atol=1e-9):
        raise ValueError(f"{label} must contain finite Hermitian matrices")
    return x


def thermal_basis(h, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("positive preparation temperature required")
    energy, basis = eigh(hermitian('H0', h))
    occupation = np.exp(-(energy-energy[0])/(KB*temperature))
    return basis, occupation/occupation.sum()


def radial_trace(time, h0, midpoints, mu, alpha, temperature, pulse=.001):
    """Paired unitary dipole kicks on a supplied path; alpha(t) is lab projected."""
    dt = duration(time)
    v, pop = thermal_basis(h0, temperature)
    if not np.isfinite(pulse) or pulse <= 0:
        raise ValueError("Finite positive kick required")
    h = hermitian('H_mid', midpoints)
    read = hermitian('alpha', alpha)
    if h.shape != (len(time)-1,*h0.shape) or read.shape != (len(time),*h0.shape) or mu.shape != h0.shape:
        raise ValueError("H, dipole and Raman operator basis or time shapes differ")
    d, q = eigh(hermitian('mu', mu))
    kick = (q*np.exp(1j*pulse*d)) @ q.conj().T
    rho = (v*pop) @ v.conj().T
    source = (kick@rho@kick.conj().T - kick.conj().T@rho@kick)/(2*pulse)
    out = np.empty(len(time))
    out[0] = np.einsum('ij,ji',source,read[0]).real
    for i, m in enumerate(h,1):
        e, u = eigh(m)
        step = (u*np.exp(-1j*(e-e[0])*dt/HBAR)) @ u.conj().T
        source = step @ source @ step.conj().T
        out[i] = np.einsum('ij,ji',source,read[i]).real
    return out
