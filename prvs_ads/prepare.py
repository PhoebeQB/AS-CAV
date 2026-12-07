"""Project matching gas/interface grid energies and optical functions into the lab-input format."""
import argparse
from pathlib import Path
import numpy as np
from .response import duration, hermitian, transferred_potential


def local_matrix(grid_values, basis):
    """<i|f|j> at DVR nodes. Basis columns include square-root quadrature weights."""
    values = np.asarray(grid_values)
    if values.shape[-1] != basis.shape[0] or not np.isrealobj(values) or not np.isfinite(values).all():
        raise ValueError("Local grid functions must be finite, real and share the DVR nodes")
    return np.einsum('qi,...q,qj->...ij',basis.conj(),values,basis,optimize=True)


def prepare(source, output):
    """Original and transferred Hamiltonians on one supplied environment history."""
    with np.load(source,allow_pickle=False) as z:
        basis=z['basis']; time=z['time_fs']; duration(time)
        if basis.ndim!=2 or not np.isfinite(basis).all() or not np.allclose(
                basis.conj().T@basis,np.eye(basis.shape[1]),rtol=0,atol=1e-9):
            raise ValueError("Expected quadrature-weighted orthonormal basis columns")
        surface=z['surface_eV']; high=z['gas_reference_eV']; low=z['gas_baseline_eV']
        if surface.shape!=(len(time),len(basis)) or high.shape!=(len(basis),) or low.shape!=high.shape:
            raise ValueError("Provide initial potential, then one midpoint per time interval")
        kinetic=hermitian('kinetic_eV',z['kinetic_eV'])
        if kinetic.shape not in ((basis.shape[1],)*2,(len(time),basis.shape[1],basis.shape[1])):
            raise ValueError("Provide constant kinetic matrix or initial and midpoint matrices")
        if z['dipole0'].shape!=(len(basis),) or z['alpha'].shape!=(len(time),len(basis)):
            raise ValueError("Supply the initial dipole and alpha at every observation time")
        H=kinetic+local_matrix(surface,basis)
        Hc=kinetic+local_matrix(transferred_potential(surface,high,low),basis)
        mu=local_matrix(z['dipole0'],basis)
        alpha=local_matrix(z['alpha'],basis)
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,time_fs=time,initial_eV=np.stack((H[0],Hc[0])),
        midpoint_eV=np.stack((H[1:],Hc[1:]),axis=1),dipole=np.stack((mu,mu)),
        lab_readout=np.stack((alpha,alpha),axis=1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.output.suffix!='.npz': p.error('output must end in .npz')
    prepare(args.source,args.output)
