# From molecular potentials to a polarized spectrum

Panel a shows how the gas-phase energy difference and the original interface potential enter a common adsorbate Hamiltonian. The infrared pulse prepares a vibrational response. The polarizability reads that response along the trajectory. Optical projection gives four polarization channels. Panel b separates the physical SFG process into a beam diagram and an energy-level diagram.

| File | Quantity or purpose |
|---|---|
| `plot_method.py` | Draws the complete figure and each panel separately. |
| `methyl-gas-slice.csv` | Relative energies in eV versus C–H length in Å. The inset uses the equal-bond, 120° planar cut of the free-methyl reference and baseline potentials. |
| `signed-response-cut.csv` | First 52 fs of the corrected methyl response, averaged over the two original-potential histories. The column `mean_Rzzz` is the signed surface-normal dipole–polarizability response. |
| `polarized-spectra.csv` | The full 10 ps methyl fields and intensities on the original wavenumber axis. Panel a shows four traces on separate baselines over 850–3400 cm⁻¹. |
| `methyl-atop-reference.csv`, `pt-atop-patch.csv` | Positions in Å for the methyl and first-layer Pt atoms in the optical diagram. Beam directions and level heights are schematic. |
| `methyl_ball_and_stick.py` | Renders the reference adsorption geometry used in the beam diagram. |
| `adsorbate_figure_style.py` | Shared type settings and colours. |
| `caption.md` | English and Chinese captions. |

From the repository root run `python reproduce_article.py` with NumPy, SciPy and Matplotlib. The script produces `adsorbate-method` (both panels), `calculation-flow` and `sfg-principle`. The project checkout reads the full spectra from Figure 5. The time cut is from the paired 200 K methyl calculation. The electronic methyl reference is the published [Adam et al. potential](https://doi.org/10.1063/1.4938253).
