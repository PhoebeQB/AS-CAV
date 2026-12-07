# Repository guide

Start with the [installation and example commands](README.md). The two demonstrations use the same package and report different optical observables.

| Files | Purpose |
|---|---|
| [prvs_ads](prvs_ads) and [WORKFLOW.md](WORKFLOW.md) | Package entry point, preparation of matched potentials and Hamiltonians, quantum propagation, environmental feedback interface, and optical projection for a new adsorbate. |
| [CO/Pt(111)](examples/co-pt/README.md) | Case settings, projected radial Hamiltonians and optical matrices for the dynamic spectrum. The optional bond scan combines the PBE gas and surface columns with an external reference table. |
| [CH₃/Pt(111)](examples/ch3-pt/README.md) | Case settings, projected Hamiltonian and gas difference, potential basis, both environment histories, and polarization weights. The example guide describes each array. |
| [examples/verify.py](examples/verify.py) and [workflow tests](tests/test_workflow.py) | Compare reconstructed signals and peaks with the article data and check the propagation and optical operations on small systems. |
| [methyl gas inputs](data/methyl/gas-pbe) | Our PBE electronic samples and fitted gas-difference coefficients. |
| [methyl_delta.py](analysis/methyl_delta.py), [adam_reference.py](analysis/adam_reference.py), [vibrational_dvr.py](analysis/vibrational_dvr.py) | Evaluate the fitted methyl correction, call the external methyl reference, or solve the one-dimensional CO radial Hamiltonian. |
| [Figure inputs](article/README.md) and [reproduce_article.py](reproduce_article.py) | Source-file descriptions and rendering commands for the seven main figures. |
| [Article and supplement tables](article/tables/README.md) | Table 1 and Tables S1–S9 with column headings and units as printed. |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Reference surfaces, source data, attribution and upstream access instructions. |
