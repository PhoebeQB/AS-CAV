# Article data and figure guide

Run `python reproduce_article.py` at the repository root. Energies, wavenumbers, time and spectral components are identified in the data headers. The common [figure style](adsorbate_figure_style.py) defines fonts and colours.

| Figure | Directory | Reconstruction and physical meaning |
|---|---|---|
| 1 | [method](method/README.md) | Two-input potential assembly, nuclear propagation and optical projection. The separate beam and level diagrams explain vibrational sum-frequency generation. The folder guide documents each input. |
| 2 | [co](co) | `response-2544fs.csv` is the signed radial quantum response on the two near-atop histories. `published-fit.csv` is the experimental fit from Roeterdink et al. `plot_co_atop_dynamic.py` applies the instrument response and a common complex Pt background. |
| 3 | [methyl](methyl) | `matched-ppp-fields.csv` holds the original- and corrected-potential complex ppp fields for 8 and 10 ps. `experimental-markers-reviewed.json` contains the digitized Marsh intensities and single-resonance fit. `plot_matched_ppp.py` overlays the measured markers and fitted curve with both ppp predictions on the native frequency axis. |
| 4 | [methyl](methyl) | `response-10000fs.csv` is the signed symmetric-stretch response and `spectrum-10000fs.csv` gives its Fourier transform. `plot_methyl_repaired_response.py` uses the projected infrared bands with a 4 cm⁻¹ Gaussian instrument width. `summary.json` identifies the matched 191-state columns and `rotation-repair.json` identifies the thermal preparation and observation time. |
| 5 | [polarization](polarization) | `signed-tensor-response.csv` gives the time-dependent components. `polarized-spectra.csv` gives complex fields and independently normalized intensities. `ppp-tensor-weights.csv` specifies optical projection coefficients. `plot_methyl_polarized_sfg.py` draws the four spectra using `band-families.csv` for band ranges. `band-assignments.csv` identifies transition groups and `reference-transition-probes.csv` gives their molecular character. `spectrum-receipt.json` specifies which response and window produced the tabulation. |
| 6 and S3 | [mechanism](mechanism) | `bend-interaction-display.npz` gives the two corrected stretch–bend interaction energies (meV) in Fig. 6(a,d), sampled on a 61 × 61 grid over symmetric stretch (±0.225 Å) and bending angle (±30°). `shape-maps.npz` retains the original cuts and the stretch potentials used in Fig. S3. `symmetry-densities.npz` gives projected vibrational probability densities. `state-probes.csv` contains the stretch and bending probes, and `switch-analysis.json` records the energies and transition-strength changes when restoring the cubic interaction. `plot_symmetry.py` draws the potential and probability maps. |
| 7 | [polarization](polarization) | `azimuth-readout-sps.csv` contains the full, fixed-azimuth and rotating-azimuth readouts. `plot_azimuth_comparison.py` compares their asymmetric bend and stretch bands. |

## Supporting numerical data

| File in [validation](validation) | Quantity |
|---|---|
| `methyl-dynamic-band-positions.csv` | Window dependence of the paired band positions. |
| `methyl-background-window-checks.csv` | Optical background and observation-window checks. |
| `methyl-corrected-static-controls.csv` | Basis, quadrature and vibrational-state checks on the corrected potential. |
| `directional-force-consistency.csv` | Force projections used to check the local surface representation. |
| `harmonic-consistency.csv` | Comparison of the local harmonic frequencies. |

| File in [optics](optics) | Quantity |
|---|---|
| `optical-coefficients-W191.npz` | Dipole and polarizability coefficients and their projected nuclear operators in the common 191-state basis. |
| `fixed-geometry-intensities.npz` | Reference-geometry optical sensitivity to the electronic displacement step. |
| `peak-ratios.csv` | Reference-geometry overtone-to-stretch intensity ratios used for the optical convergence test. |
