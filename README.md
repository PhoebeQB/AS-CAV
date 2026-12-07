# PRVS-Ads

**Polarization-resolved vibrational spectra of adsorbates.** This repository accompanies *Molecular model for polarization-resolved vibrational spectra of small adsorbates on metals*. It implements gas-to-interface potential transfer, vibrational quantum propagation and optical projection. Two worked examples reproduce the original- and transferred-potential band positions on Pt(111).

## Run the examples

Clone the repository and run the commands below from its root with Python 3.10 or newer. The workflow needs NumPy and SciPy. The figure scripts additionally use the packages in `requirements.txt`.

```sh
python -m pip install .
python -m prvs_ads examples/co-pt/case.json --out runs/co
python examples/verify.py co-pt runs/co
python -m prvs_ads examples/ch3-pt/case.json --start response --out runs/methyl
python examples/verify.py ch3-pt runs/methyl
```

The CO example starts from the projected radial Hamiltonians and optical operators. The quick methyl example starts from the signed 10 ps signals and reconstructs two infrared bands and four complex SFG polarization channels. To propagate all 191 methyl states on the two recorded histories, omit `--start response` and use a new output directory. `--steps 12` provides a short operator-level check. Runs write a time series, spectra and a JSON summary; prefix checks write the time series only.

* [CO/Pt(111)](examples/co-pt/README.md) includes the gas/interface potential assembly, an independent bond-scan calculation and the 2.544 ps quantum response.
* [CH₃/Pt(111)](examples/ch3-pt/README.md) includes the six-mode gas correction, the split Hamiltonian, the two 10 ps environment histories in projected form, and the optical tensors.
* [Use your own adsorbate](WORKFLOW.md) describes grid and matrix inputs, self-consistent environmental forces, thermal preparation and polarized readout. The electronic potentials and optical operators are specific to the system.

## Numerical benchmarks

| Dynamic observable (cm⁻¹) | Original potential | Model with gas-phase reference | Experiment |
|---|---:|---:|---:|
| Near-atop CO stretch | 2006.27 | 2080.13 | 2083.5 |
| Methyl symmetric stretch, infrared projection | 2828.71 | 2900.23 | 2883 |
| Methyl bending overtone, infrared projection | 2666.26 | 2772.76 | 2755 |
| Methyl band separation | 162.45 | 127.47 | 128 |

**Reproduce the figures.** Install the dependencies with `python -m pip install -r requirements.txt`, then run `python reproduce_article.py`. The figures appear in `figures/article/`. View the [method figure](figures/article/adsorbate-method.png) and the [four polarization spectra](figures/article/methyl-polarized-sfg-10ps.png). The calculation diagram and the SFG beam and level diagram can also be used separately. See the [article data guide](article/README.md) for individual file descriptions.

CO uses the continuous 2.544 ps near-atop interval on each potential and the surface-normal optical response. For methyl, both Hamiltonians evolve on the same two 10 ps environment histories from one preparation at 200 K, each with its own initial thermal density matrix. The infrared projection gives the two-band test. The SFG calculation additionally uses the dipole and polarizability tensor and the polarization projection. The band positions above refer to intrinsic CO and infrared-projected methyl, respectively. The experimental SFG intensity maximum and the fitted resonance centre are separate observables.

**Experiments and electronic references.** The methyl SFG comparison uses digitized intensities from [Marsh et al.](https://doi.org/10.1021/jp051718+), the methyl doublet uses infrared bands from [Ueta et al.](https://doi.org/10.1039/C3CP52244J), and the CO comparison uses the resonance and published fit from [Roeterdink et al.](https://doi.org/10.1063/1.1802291). The gas-phase electronic surfaces are those of [Adam et al. for methyl](https://doi.org/10.1063/1.4938253) and [Koput for CO](https://doi.org/10.1021/acs.jctc.4c01082).

[File guide](FILE_GUIDE.md) · [External scientific inputs and reuse terms](THIRD_PARTY.md)
