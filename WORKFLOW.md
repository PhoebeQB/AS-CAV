# Apply PRVS-Ads to another adsorbate

## 1. Assemble a matched molecular and interface Hamiltonian

Start with a baseline interface potential, a gas potential calculated at the same electronic-structure level and a high-level gas reference for the same molecular species, charge and electronic state. Evaluate the two gas energies at the **same geometry** extracted from each interface configuration. Use a common energy zero (constant offsets cancel in transition frequencies). Check that the reference covers the sampled deformations. A change of metal or adsorption site requires new interface and optical inputs. A change of baseline electronic method also requires a matching gas baseline.

At internal coordinates q and environment R, the model uses

    V(q,R) = V_interface(q,R) + V_gas,reference(q) − V_gas,baseline(q).

`prvs_ads.response.transferred_potential` accepts one or many intramolecular coordinates. `prvs_ads.prepare.local_matrix` evaluates the corresponding matrix in a grid basis. The CO bond scan is a worked example. For methyl, the distributed matrix already includes the six-dimensional gas correction and its high-energy switch. See `analysis/methyl_delta.py` and `data/methyl/gas-pbe/` for the fitted permutation-invariant gas difference. The source gas PES publications and their authors' distributions are listed in the repository README.

## 2. Prepare a new optical calculation

For a fixed orthonormal grid basis, supply the following arrays in one NPZ file. M is the number of quadrature nodes, N the number of retained states, and L the number of observation times. Flatten a multidimensional grid consistently. A basis coefficient carries the square root of its quadrature weight. All potential and kinetic terms must use the same basis and energy units.

| Key | Shape | Meaning |
|---|---|---|
| time_fs | L | Equally spaced observation times, starting at zero |
| basis | M × N | Orthonormal columns |
| kinetic_eV | N × N or L × N × N | Fixed-basis kinetic operator, including any rotational terms |
| surface_eV | L × M | Baseline interface energy at the initial environment, then each interval midpoint |
| gas_reference_eV, gas_baseline_eV | M each | Gas energies on identical internal nodes |
| dipole0 | M | Initial IR dipole projected onto the chosen input polarization |
| alpha | L × M | Raman readout projected onto the laboratory axes at **observation times** |

Run `python -m prvs_ads.prepare grid.npz operators.npz`. Copy `examples/co-pt/case.json` beside the new NPZ, change the system name, temperature, history description, spectral range and search intervals, and set the operator representation to `lab`. Run `python -m prvs_ads case.json --start operators --out results`. The preparation command produces both potentials on the same supplied environment history. To use separate histories, prepare each on its own path and assemble the corresponding variant axis. For a moving basis include all required rotation/connection terms before projection. A bare instantaneous eigenvalue list does not specify time evolution.

Alternatively, provide your own Hermitian lab matrices directly: `initial_eV[variant,N,N]`, `midpoint_eV[L-1,variant,N,N]`, `dipole[variant,N,N]`, `lab_readout[L,variant,N,N]`, and `time_fs`. For each variant, the program prepares a Gibbs state and differentiates the response using two opposite unitary kicks. The `kick` is specified in reciprocal dipole units. Check by halving the kick and timestep and by changing the basis and observation duration.

## 3. Choose how the environment evolves

The two published demonstrations replay **specified paths**. To generate an independent self-consistent path on a new interface, supply an environment Hamiltonian and its canonical derivatives to `prvs_ads.feedback.MeanFieldStepper`. The provider returns the bare environmental energy and its R/P derivatives, plus the fast vibrational Hamiltonian and its R/P derivatives. The mean force includes −Tr(ρ ∂H/∂R). Exclude the fast degrees of freedom from the bare environmental energy to avoid double counting. The provider is called throughout propagation.

`signed_feedback(stepper, prepared, kick, readout, epsilon, dt_fs, steps)` evolves two physical density matrices and their environments independently. Supply an equilibrated state for each potential and a pulse callback that also changes the canonical momenta when the dipole depends on the environment. The callback for readout returns the Raman expectation in the laboratory frame. A working provider and a force-sign test are in `tests/test_workflow.py`. Save the returned time and signed response as CSV to use the same spectral stage. Electronic calculations, fitting an interface potential, and equilibrating your specific adsorption state are upstream tasks.

## 4. Project the response and read the peaks

To start from your own signed signals, copy the `traces` map in either case and run with `--start response`. For SFG use `observable: "sfg"`; for a dipole–dipole response use `"infrared"`. The resonant Fourier convention is exp(−iωt). SFG intensity uses the squared complex field; the infrared proxy uses −ν Im χ. A nonnegative Gaussian FWHM in cm⁻¹ is optional. Band searches return a null value when the maximum is on a boundary. Choose band intervals independently of the reference peaks used for validation.

For azimuthally isotropic, mirror-symmetric surfaces, supply the signed xxz, xzx, zxx and zzz components and an NPZ of complex weights indexed by frequency, polarization and component. See the methyl case for the exact schema. Use your own optical constants, angles and sample orientation. For different surface symmetry, supply all required components and weights to the response-stage interface. Average the **signed** responses over independent preparations before taking the squared magnitude. The program writes both raw and normalized results. To compare with an experiment, apply its own instrument and nonresonant-background model; the two paper-specific examples are in `article/co/` and `article/methyl/`.

Write each run to a new directory. The JSON records the starting stage, actual duration and reported peaks. `python -m unittest discover -s tests` checks the transfer, impulse sign, Fourier convention and mean-field force against analytic controls.
