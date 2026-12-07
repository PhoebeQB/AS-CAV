# Methyl on Pt(111)

The projected gas-potential difference is included in `hamiltonian.npz`. For a new molecular geometry, the source and reuse terms for the underlying Adam reference potential are listed in the [external-input guide](../../THIRD_PARTY.md).

Rebuild the 10 ps infrared band positions and the four resonant polarization spectra from the signed responses:

```sh
python -m prvs_ads examples/ch3-pt/case.json --start response --out runs/methyl-fast
python examples/verify.py ch3-pt runs/methyl-fast
```

For the nuclear dynamics, the following commands use the six-mode, 191-state Hamiltonian, the projected gas potential difference and the dipole and Raman operators. The short run checks the signed trace. The full run computes the spectra. Both potentials propagate on two original-potential quantum-feedback histories drawn from the same 200 K preparation. The gas difference enters both thermal preparation and propagation.

```sh
python -m prvs_ads examples/ch3-pt/case.json --steps 12 --out runs/methyl-short
python examples/verify.py ch3-pt runs/methyl-short
python -m prvs_ads examples/ch3-pt/case.json --out runs/methyl
python examples/verify.py ch3-pt runs/methyl
```

The Hamiltonian is split into kinetic half steps and a potential full step. The two half steps have their own rotation coefficients. A weak IR impulse acts along each lab axis. The instantaneous orientation rotates the readout polarizability back into the laboratory frame. The program averages signed responses over histories and azimuth, transforms the independent tensor components, and coherently combines them with frequency-dependent Fresnel weights. The polarization CSV contains complex fields, raw squared magnitudes, and intensities scaled to each channel's maximum. Figure 3 further applies the Marsh instrument and background model (`python reproduce_article.py`).

| Input | Contents |
|---|---|
| `hamiltonian.npz` | Corrected rotational representation of the original initial Hamiltonian, gas difference, kinetic operator bank, scalar stretch probe and action unit |
| `potential-basis-1…4.npz` | Upper triangles of the 210 Hermitian operators for the interface potential, in coefficient order |
| `history.npz` | Time-dependent kinetic and potential coefficients on both paths and proper rotations from the reference frame to the lab |
| `../../article/optics/optical-coefficients-W191.npz` | Three dipoles and nine polarizabilities in the same basis |
| `projection.npz` | Calculated complex Fresnel weights over 850–3400 cm⁻¹, ordered ppp/ssp/sps/pss and xxz/xzx/zxx/zzz, using the paper's 532 nm, 60° geometry and Pt optical constants |

The infrared-projected stretch/overtone pairs are 2828.71/2666.26 and 2900.23/2772.76 cm⁻¹. The measured pair is 2883/2755 cm⁻¹. These band positions use the scalar infrared projection, distinct from the intensity peaks of the four SFG channels. The two archived paths share an initial condition. They do not provide independent ensemble statistics.
