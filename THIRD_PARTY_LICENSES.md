# Third-party software used by CATRINA

Generated 2026-12-30 by `tools/third_party_licenses.py` from the installed package
metadata. CATRINA itself is BSD-3-Clause (`LICENSE`). Every package keeps its own license; the binaries
of an offline installer must ship each license text (the wheels contain them).

## Required at run time

| Package | Version | License | Note |
|---|---|---|---|
| numpy | 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |  |
| scipy | 1.18.1 | BSD-3-Clause |  |
| pyscf | 2.15.1 | Apache-2.0 |  |
| zquatev | 0.2.2 | BSD-2-Clause (FreeBSD; upstream README, github.com/qsimulate-open/zquatev) |  |
| h5py | 3.16.0 | BSD-3-Clause |  |
| psutil | 7.2.2 | BSD-3-Clause |  |
| threadpoolctl | 3.7.0 | BSD-3-Clause |  |
| matplotlib | 3.11.2 | Matplotlib License (PSF-based, BSD-compatible) |  |
| PySide6-Essentials | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | LGPL-3.0 option used: dynamically linked, unmodified, replaceable by the user |
| shiboken6 | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | LGPL-3.0 option used (as PySide6) |
| scikit-image | 0.26.0 | BSD-3-Clause |  |
| rdkit | 2026.9.3 | BSD-3-Clause |  |
| numba | 0.68.1 | BSD-2-Clause |  |
| llvmlite | 0.50.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |  |
| basis_set_exchange | 0.12 | BSD-3-Clause (license file of the package) |  |
| jax | 0.12.1 | Apache-2.0 |  |
| jaxlib | 0.12.1 | Apache-2.0 |  |
| ml_dtypes | 0.7.0 | Apache-2.0 |  |
| opt_einsum | 3.4.0 | MIT |  |
| cclib | 1.8.1 | BSD License |  |
| ase | 3.30.0 | LGPL-2.1-or-later |  |
| PyYAML | 6.0.3 | MIT |  |
| pyscf-properties | 0.1.0 | Apache-2.0 (license file of the package) |  |

## Optional

| Package | Version | License | Note |
|---|---|---|---|
| vtk | 9.7.2 | BSD-3-Clause |  |
| pyvista | not installed | — |  |
| pyvistaqt | not installed | — |  |
| Pillow | 13.0.0.post1 | MIT-CMU | GIF export of the VTK viewer (extra `viz`) |
| cupy-cuda12x | not installed | — |  |
| block2 | 0.5.4 | GPL-3.0-only | GPL-3.0: optional DMRG backend (extra `dmrg`), never shipped with CATRINA; a distribution or wheelhouse that bundles it must follow GPL-3.0 |
| mpi4py | 4.1.2 | BSD-3-Clause | task-level MPI of catrina-campaign (extra `mpi`) |
| trexio | 2.6.1 | BSD-3-Clause | catrina-convert --trexio (extra `interop`) |
| qcelemental | 0.51.4 | BSD-3-Clause (LICENSE of github.com/MolSSI/QCElemental) | QCSchema validation of catrina-convert --qcschema (extra `interop`) |
| ipie | 0.7.1 | Apache 2.0 | catrina-methods afqmc (extra `qmc`) |
| pyscf-forge | 1.1.1 | Apache-2.0 (LICENSE of github.com/pyscf/pyscf-forge) | --correlation lno-ccsd(t) (extra `local`) |
| mcfun | 0.3.0 | Apache-2.0 (LICENSE file of the package) | multicollinear XC kernel of the four-component DKS NMR (catrina.nmr4c_dks) |

Bundled data: Basis Set Exchange basis-set library (BSD-3-Clause); libcint and libxc are compiled into
PySCF's wheels (libcint BSD-2-Clause, libxc MPL-2.0).

## Distribution notes

* **PySide6/shiboken6 (LGPL-3.0 option).** CATRINA imports the unmodified wheels from PyPI; they are
  dynamically loaded shared libraries in the user's environment and can be replaced by any compatible
  version (`pip install PySide6-Essentials==<version>`). An installer that ships them must include their
  licence texts (contained in the wheels) and must not prevent their replacement.
* **block2 (GPL-3.0-only).** Optional, installed only on request (`catrina[dmrg]`), never shipped with
  CATRINA. A wheelhouse built with `--extras dmrg` contains GPL software.
* A CycloneDX software bill of materials (`sbom.cdx.json`) and the SHA-256 list of a wheelhouse
  (`SHA256SUMS`, `tools/build_wheelhouse.py`) record the exact versions distributed.
* This list is not legal advice.

## Fetched by the user, never shipped

| Package | License | Note |
|---|---|---|
| mpi4pyscf | GPL-3.0 | `catrina-mpi fetch` clones github.com/pyscf/mpi4pyscf into ~/.local/share/catrina |
| ACCDB | GPL-3.0 | `catrina-benchsets fetch` clones github.com/peverati/ACCDB; tests/data/accdb_mini holds two W4-11 reactions and four geometries from it |
| libcint (F12 build) | BSD-2-Clause | `catrina-f12 build` clones github.com/sunqm/libcint v6.2.0 and compiles it with WITH_F12 into ~/.local/share/catrina (MP2-F12) |

## Independent programs used only to produce reference numbers (not used by CATRINA)

| Program | License | Reference data |
|---|---|---|
| OpenMolcas 23.10 | LGPL-2.1 | tests/data/openmolcas_lih: MS-/XMS-CASPT2 inputs and printed energies |
| Prism (Sokolov group) | GPL-3.0 | tests/data/prism_qdnevpt2: QD-NEVPT2 energies and the driver script (the script imports Prism, which is not shipped) |
| Psi4 | LGPL-3.0 | MP2-F12/3C(FIX) water numbers of its test mp2f12-1 (tests/unit/test_f12.py) |
