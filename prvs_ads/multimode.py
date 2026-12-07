"""Replay a projected, time-dependent coupled Hamiltonian on stored histories."""
from math import lgamma, log
import numpy as np
from scipy.sparse.linalg import expm_multiply
from .response import hermitian, thermal_basis


def propagate_action(h, step, state, hbar):
    """Apply exp(-i H dt/hbar); a scalar phase cancels from the readout."""
    g = (-1j*step/hbar)*h
    g.flat[::len(g)+1] -= g.trace()/len(g)
    radius = np.linalg.norm(g, np.inf)
    if radius == 0:
        return state
    # For an anti-Hermitian generator the integral remainder is <= r^n/n!.
    for n in range(4, 70):
        if (n+1)*log(radius)-lgamma(n+2) < log(2e-15):
            break
    else:
        return expm_multiply(g, state, traceA=0.)
    result = state.copy()
    term = state
    for k in range(1, n+1):
        term = (g @ term)/k
        result += term
    return result


def unpack_terms(paths, dim):
    i, j = np.triu_indices(dim)
    blocks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            upper = f['upper']
        mat = np.zeros((len(upper),dim,dim), dtype=upper.dtype)
        mat[:,i,j] = upper
        mat[:,j,i] = upper.conj()
        blocks.append(hermitian("potential basis",mat))
    return np.concatenate(blocks)


def coupled_trace(h0, delta, kinetic, potential, k, v, orientations, operators,
                  probe, dt, hbar, temperature, block_size=12):
    """Average signed responses across paths after separate kicks in lab x,y,z.

    Arrays: k[step,path,half,term], v[step,path,term], O[time,path,lab,ref].
    Returns a scalar autocorrelation response and four azimuth-averaged components.
    """
    nstep, paths = v.shape[:2]
    n = len(h0)
    if k.shape != (nstep,paths,2,len(kinetic)) or v.shape[2:] != (len(potential),):
        raise ValueError("K/V histories and operator banks are incompatible")
    if orientations.shape != (nstep+1,paths,3,3) or operators.shape != (12,n,n):
        raise ValueError("One rotation per endpoint and twelve optical matrices required")
    if (not all(np.isfinite(a).all() for a in (k,v,orientations))
            or not np.allclose(orientations @ orientations.swapaxes(-1,-2),np.eye(3),atol=1e-9)
            or not np.allclose(np.linalg.det(orientations),1,atol=1e-9)):
        raise ValueError("Histories must be finite and rotations proper")
    evec, pop = thermal_basis(h0+delta,temperature)
    keep = np.cumsum(pop[::-1])[::-1] > 3e-15
    G = evec[:,keep]*np.sqrt(pop[keep])
    rank = G.shape[1]
    read = np.concatenate([operators[3:],probe[None]])
    sources = np.einsum('pij,jab->piab',orientations[0],operators[:3])
    states = []
    for mu in sources:
        excited = np.concatenate([mu,probe[None]]) @ G
        states.append(np.column_stack([G,*excited]).astype(complex))
    out = np.zeros((nstep+1,5))
    def observe(s, R):
        g = s[:,:rank]
        tangents = s[:,rank:].reshape(n,4,rank).transpose(1,0,2)
        values = (-2/hbar)*np.einsum('oij,kij->ok',(read @ g).conj(),tangents).imag
        lab = np.einsum('ia,jb,abk->ijk',R,R,values[:9,:3].reshape(3,3,3))
        return np.array([values[9,3],(lab[0,0,2]+lab[1,1,2])/2,
                         (lab[0,2,0]+lab[1,2,1])/2,(lab[2,0,0]+lab[2,1,1])/2,lab[2,2,2]])
    for b, s in enumerate(states):
        out[0] += observe(s,orientations[0,b])/paths
    for start in range(0,nstep,block_size):
        stop=min(start+block_size,nstep)
        span=stop-start
        halves=(k[start:stop] @ kinetic.reshape(len(kinetic),-1)).reshape(span,paths,2,n,n)
        whole=(v[start:stop] @ potential.reshape(len(potential),-1)).reshape(span,paths,n,n)+delta
        for j in range(span):
            t=start+j+1
            for b,s in enumerate(states):
                s=propagate_action(halves[j,b,0],.5*dt,s,hbar)
                s=propagate_action(whole[j,b],dt,s,hbar)
                states[b]=propagate_action(halves[j,b,1],.5*dt,s,hbar)
                out[t] += observe(states[b],orientations[t,b])/paths
    return out
