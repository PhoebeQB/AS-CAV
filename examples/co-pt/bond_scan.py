"""Rebuild the fixed-environment CO fundamentals using the user's Koput Table S1."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from prvs_ads.response import transferred_potential
from vibrational_dvr import solve_conditional_pes_sinc_dvr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table_s1", type=Path, help="Two columns without a header: r (bohr), CV+H+R (hartree)")
    args = parser.parse_args()
    reference = np.loadtxt(args.table_s1, ndmin=2)
    if reference.shape != (66, 2) or not np.isfinite(reference).all():
        parser.error("Supply all 66 rows of Table S1, with the two indicated columns.")
    r, energy = reference.T
    if not np.all(np.diff(r) > 0) or not np.allclose(r[[0, -1]], [1.6, 3.3]):
        parser.error("Check the bond-length column and its units.")
    scan = np.genfromtxt(Path(__file__).with_name("baseline-scan.csv"), delimiter=",", names=True)
    reference_curve = CubicSpline(r * 0.529177210544, (energy - energy.min()) * 27.211386245981,
                                  extrapolate=False)
    grid = scan["bond_A"]
    gas_eV = reference_curve(grid) - reference_curve(1.1550839599556224)
    original = scan["surface_pbe_eV"]
    corrected = transferred_potential(original, gas_eV, scan["gas_pbe_eV"])
    for label, curve, expected in (("original", original, 2013.54), ("transferred", corrected, 2082.65)):
        state = solve_conditional_pes_sinc_dvr(grid, curve, reduced_mass_amu=6.8562086380025615)
        print(f"{label}: {state.fundamental_cm1:.3f} cm^-1")
        np.testing.assert_allclose(state.fundamental_cm1, expected, rtol=0, atol=0.10)


if __name__ == "__main__":
    main()
