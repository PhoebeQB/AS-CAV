# CO on atop Pt(111)

From the repository root:

```sh
python -m prvs_ads examples/co-pt/case.json --out runs/co
python examples/verify.py co-pt runs/co
```

Each of the two 273 K near-atop histories has 5088 propagation intervals of 0.5 fs. `operators.npz` provides the initial and midpoint radial Hamiltonians (10 retained states), the bond-axis projection and the dipole and parallel/perpendicular polarizability operators in that **same basis**. The program prepares a Gibbs density matrix per potential, applies opposite weak IR kicks, propagates the signed difference and reads the laboratory zz polarizability. The Fourier transform gives intrinsic peaks at 2006.27 and 2080.13 cm⁻¹. The reported experimental fitted resonance is 2083.5 cm⁻¹. For the instrument gate, shared nonresonant background and measurement overlay, run `python reproduce_article.py` (Fig. 2).

These archived environments evolved separately on the two potentials without quantum feedback. The continuous near-atop interval is 2.544 ps. The resulting linewidth is window-limited.

## Optional independent bond scan

Download the [Koput supporting information](https://doi.org/10.1021/acs.jctc.4c01082.s001). Export the 66 rows of Table S1 to a whitespace-delimited text file with two columns, bond length in bohr and the CV+H+R Born–Oppenheimer energy in hartree, without a header. Run the command below. It combines those data with the supplied PBE gas and interface curves and solves both radial Hamiltonians. The two fixed-geometry fundamentals are 2013.54 and 2082.65 cm⁻¹. The dynamic example above needs only the supplied projected operators.

```sh
python examples/co-pt/bond_scan.py path/to/koput-s1.txt
```
