"""Gas-phase energy correction in eV for C,H,H,H coordinates in angstrom."""
import itertools
import numpy as np

PERM = np.array(list(itertools.permutations(range(3))))
PERM = np.column_stack((PERM, PERM + 3))


def internal_xyz(xyz):
    bond = xyz[..., 1:, :] - xyz[..., :1, :]
    r = np.linalg.norm(bond, axis=-1)
    unit = bond / r[..., None]
    cosine = np.einsum('...ij,...ij->...i', unit[..., [1, 2, 0], :], unit[..., [2, 0, 1], :])
    return r, np.arccos(np.clip(cosine, -1., 1.))
def symmetric_orbits(order):
    canonical = {}
    for degree in range(order + 1):
        for axes in itertools.combinations_with_replacement(range(6), degree):
            orbit = np.unique(np.sort(np.take(PERM, np.array(axes, dtype=int), axis=1), axis=1), axis=0)
            canonical.setdefault(tuple(orbit[0]), orbit)
    return list(canonical.values())

def internal_values(geometry):
    lengths, angles = internal_xyz(geometry)
    stretch = (1 - np.exp(-2.4 * (lengths - 1.087))) / .24
    bend = (angles - 2 * np.pi / 3) / .20
    return np.concatenate((stretch, bend), axis=-1)

def feature_matrix(scaled, orbits):
    values = np.empty((len(scaled), len(orbits)))
    for i, orbit in enumerate(orbits):
        values[:, i] = scaled[:, orbit].prod(axis=-1).mean(axis=-1)
    return values

def domain_switch(energy, range_eV):
    begin, end = range_eV
    p = np.clip((energy - begin) / (end - begin), 0, 1)
    return 1 - p**3 * (10 - 15 * p + 6 * p**2)
 
def surface_correction(xyz, reference_above_minimum_eV, parameters):
    """Reference energies are Adam PES-1 energies relative to its planar minimum."""
    geometries = np.asarray(xyz, dtype=float).reshape(-1, 4, 3)
    reference = np.asarray(reference_above_minimum_eV, dtype=float).reshape(-1)
    if len(geometries) != len(reference):
        raise ValueError("Supply one reference energy per geometry")
    features = feature_matrix(internal_values(geometries), symmetric_orbits(parameters["order"]))
    return -(features @ parameters["coefficients_eV"]) * domain_switch(reference, parameters["transition_eV"])
