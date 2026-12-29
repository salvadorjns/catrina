# Third-party software used by CATRINA

Generated 2026-12-02 by `tools/third_party_licenses.py` from the installed package
metadata. CATRINA itself is BSD-3-Clause (`LICENSE`). Every package keeps its own license; the binaries
of an offline installer must ship each license text (the wheels contain them).

## Required at run time

| Package | Version | License | Note |
|---|---|---|---|
| numpy | 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |  |
| scipy | 1.18.1 | BSD-3-Clause |  |
| pyscf | 2.15.0 | Apache-2.0 |  |
| zquatev | 0.2.2 | BSD-2-Clause (FreeBSD; upstream README, github.com/qsimulate-open/zquatev) |  |
| h5py | 3.16.0 | BSD-3-Clause |  |
| psutil | 7.2.2 | BSD-3-Clause |  |
| threadpoolctl | 3.7.0 | BSD-3-Clause |  |
| matplotlib | 3.11.2 | Matplotlib License (PSF-based, BSD-compatible) |  |
| PySide6-Essentials | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | LGPL-3.0 option used: dynamically linked, unmodified, replaceable by the user |
| shiboken6 | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | LGPL-3.0 option used (as PySide6) |
| scikit-image | 0.26.0 | BSD-3-Clause |  |
| rdkit | 2026.9.2 | BSD-3-Clause |  |
| numba | 0.68.1 | BSD-2-Clause |  |
| llvmlite | 0.50.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |  |
| basis_set_exchange | 0.12 | BSD-3-Clause (license file of the package) |  |
| cclib | 1.8.1 | BSD-3-Clause | reads the outputs of other programs; tests/data/other_programs holds files of its regression data (BSD-3-Clause) |
| jax | 0.12.1 | Apache-2.0 |  |
| jaxlib | 0.12.1 | Apache-2.0 |  |
| ml_dtypes | 0.7.0 | Apache-2.0 |  |
| opt_einsum | 3.4.0 | MIT |  |
| ase | 3.30.0 | LGPL-2.1-or-later | periodic cells, TIP3P water, QM/MM; used as an unmodified, separately installed library |
| PyYAML | 6.0.3 | MIT | YAML input cards and campaign files |
| pyscf-properties | 0.1.0 | Apache-2.0 | NMR, magnetizability, spin-spin, hyperfine, hyperpolarizability; the installers ship a wheel built unmodified from github.com/pyscf/properties commit 4eee5a4 (PyPI's 0.1.0 predates PySCF 2.15's CPHF solver) |

## Optional

| Package | Version | License | Note |
|---|---|---|---|
| vtk | 9.7.2 | BSD-3-Clause |  |
| pyvista | 0.49.2 | MIT |  |
| pyvistaqt | 0.13.2 | MIT |  |
| Pillow | 12.3.0 | MIT-CMU | GIF export of the VTK viewer (extra `viz`) |
| cupy-cuda12x | not installed | — |  |
| block2 | 0.5.4 | GPL-3.0-only | GPL-3.0: optional DMRG backend (extra `dmrg`), never shipped with CATRINA; a distribution or wheelhouse that bundles it must follow GPL-3.0 |
| mpi4py | not installed | — | task-level MPI of catrina-campaign (extra `mpi`) |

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
