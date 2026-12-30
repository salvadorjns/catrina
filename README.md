# CATRINA 1.0

**C**hemical **A**toms via **T**opology: **R**elativistic **I**ntegration and **N**umerical **A**nalysis
*Relativistic quantum chemistry, elegantly drawn.*

CATRINA computes the electron density of a molecule with the four-component Dirac–Hartree–Fock
method (Dirac–Coulomb–Breit Hamiltonian, spin–orbit coupling included), isolates its electronic
part by an exact two-component (MMF-X2C) decoupling and analyses it with the Quantum Theory of
Atoms in Molecules (QTAIM): critical points, bond paths and the molecular graph, atomic basins,
charges, localization and delocalization indices, and the Laplacian of the density, which shows
where electronic charge concentrates and where it is depleted. Correlated densities (MP2, CISD,
CCSD, CCSD(T), CASCI on the four-component spinors) can be analysed as well, with localization and
delocalization indices from their pair density. Atomic charges are QTAIM (Bader) charges: electrons
integrated over zero-flux atomic basins, not Hirshfeld or Mulliken charges.

**What CATRINA is built on.** CATRINA does not need ORCA or AIMAll for its own calculations: the SCF
programs (NR, DKH, X2C, ZORA, four-component), the correlated methods, the QTAIM engine and the analyses are
CATRINA's formulations and drivers. They rest on open libraries, which are required dependencies: PySCF and
libcint (Gaussian integrals, basis-set handling, numerical integration grids and some solvers and
properties, which are named in the manual where they are used), Libxc (exchange–correlation functionals),
zquatev, NumPy/SciPy, JAX and Numba. "CATRINA depends on no external scientific package" would be wrong;
"CATRINA implements its own formulations and drivers on top of libcint/PySCF/Libxc" is accurate.

**Maturity.** `docs/frontier/SUBSYSTEMS_STATUS.md` lists every capability with its evidence;
`docs/frontier/EVIDENCE_LEVELS.md` gives the evidence level of every test (contract, cross-implementation,
independent physical reference) and what its oracle shares with CATRINA; `docs/frontier/COMPATIBILITY_MATRIX.md`
lists which combinations of method, Hamiltonian, integral mode, open shell, spin–orbit coupling, field,
solvent and property are implemented. Capabilities not listed there are not available.

The desktop interface runs the calculations, shows each step as it happens and lets you explore
the results:

* **New molecule**: XYZ coordinates, a molecule drawn in the built-in builder, a SMILES or a
  .mol/.sdf/.pdb file. **Calculate in CATRINA** needs nothing else: the basis set comes from the
  Basis Set Exchange library installed with CATRINA (Dyall bases for every element up to Og, Z = 118),
  the reference orbitals are computed inside CATRINA, and every nucleus gets its finite size.
  Optionally, with ORCA installed, an ORCA `.gbw` can be generated and used instead.
* **Run**: choose one or more structure or `.gbw` files from any folders; they are computed one after
  another, each in its own folder, with a progress window that reports every stage.
* **3D viewer** (the look of the engine's HTML viewer, drawn without OpenGL so it works on any
  computer): molecular graph, critical points chosen one by one from a list, atomic basin paths,
  interatomic-surface paths, ρ = 0.001 envelopes, Cartesian axes; rotate, zoom (wheel), click any
  atom or critical point for its coordinates and all its computed values; sizes in View ▸ Appearance.
* **Laplacian CPs**: the critical points of L = −∇²ρ in the valence shell of each atom (charge
  concentrations CC and depletions CD), drawn with a colour code.
* **Contour maps** and **vector maps** (gradient paths, interatomic-surface traces, ∇L field
  lines) on a plane given by three points or by a point and two vectors; **isosurfaces** and
  Gaussian cube files. Every map zooms with the mouse wheel and is computed again for the zoomed
  region, so it stays sharp with the same colour scale. Figures are saved (PNG 300 dpi, PDF, SVG)
  in the `images` folder of each result.
* **Export and 3D overlay of maps and cubes**: every plane map can be saved as a CATRINA plane file
  (`.cplane.npz`, re-openable), CSV, gnuplot data or a one-layer cube, and placed in its plane in the
  3D view of the molecule (as in AIMStudio); a click on it gives every value at that point. Cubes can be
  exported as CSV or NumPy arrays.
* **Tables** (Tools ▸ Tables, Ctrl+T): choose atoms, critical points, Laplacian critical points,
  critical rings or atom pairs and the properties (with units), then copy the table into
  Excel/Word or save it as CSV, LaTeX (booktabs) or Markdown.
* Every property has a short explanation of what it is and how to read it (hover, or the info
  line under each selector).
* **Any computer**: CATRINA describes the computer in its log and adapts threads, memory and block
  sizes to it, runs at low priority so the desktop never freezes, and uses an NVIDIA graphics card
  (CuPy) for the density products when it passes a double-precision self-test and is faster than the
  processor (`--gpu auto|on|off`). Results do not depend on any of this.
* **How to cite** (Help menu, home page, `HOW_TO_CITE.txt` in every result): APA text or BibTeX.

The name: *La Calavera Catrina*, the elegant skeleton etched by José Guadalupe Posada and named by
Diego Rivera, is one of the best-known images of Mexico. A molecular graph is the skeleton of a
molecule. The manual (Help ▸ User manual) tells the story and gives the Spanish translation.

## Installation

### Linux (any distribution) and macOS: one file

```bash
bash CATRINA_v1.0_desktop.sh
```

The file contains the whole program and installs, updates (run it again) and checks CATRINA. It does
not use the Python of the system, conda, `venv`/`ensurepip` or sudo: it gets
[uv](https://github.com/astral-sh/uv) (embedded for Linux x86_64) and with it a private Python 3.12
and every library into `~/.local/share/catrina`, verifies that every module imports, that the bundled
zquatev (precompiled for Linux x86_64/aarch64 with glibc ≥ 2.17 and macOS 11+) works and that the
installed files are the ones in the installer, then links the commands into `~/.local/bin` and adds
CATRINA to the applications menu. Options: `--prefix DIR`, `--no-desktop`, `--no-optional`,
`--offline WHEELHOUSE`, `--yes`, `--uninstall`. The log is `~/.local/share/catrina/install.log`.
From an unpacked source folder, `bash installer/install_linux.sh` does the same.

### Windows 10 (version 1809 or newer) and Windows 11, 64-bit

Double-click `CATRINA_v1.0_desktop_windows.bat` (one file; the program is inside it). From an
extracted source ZIP, `installer\install_windows.bat` does the same.

No administrator rights are needed. Everything is installed for the current user in
`%LOCALAPPDATA%\CATRINA`: a private Python 3.12, and CATRINA with all its libraries (about 1 GB is
downloaded; 5–20 minutes). CATRINA runs natively on Windows: PySCF publishes Windows builds, and
the quaternion eigensolver zquatev is shipped as a ready-made Windows build
(`installer/windows_wheels`). The window never closes on its own: at the end it says whether the
installation worked, and the log is in `%LOCALAPPDATA%\CATRINA\install.log`. A **CATRINA**
shortcut with its icon is created on the desktop and in the Start menu (plus *CATRINA (with
console)* and *CATRINA diagnose* for troubleshooting). With an NVIDIA card the installer also installs
CuPy (optional; never fatal). If something fails, run *CATRINA diagnose* (or Help ▸ Diagnose this
installation) and send `catrina_diagnose.txt`. If CATRINA ever stops unexpectedly, the details are in
`%LOCALAPPDATA%\CATRINA\crash.log`.

### ORCA

ORCA is free for academic use but must be downloaded personally from the ORCA forum
(<https://orcaforum.kofo.mpg.de>). Install it (the Windows or the Linux version, as your computer) and choose
its folder in **File ▸ Settings**. ORCA is optional: CATRINA calculates from a structure file without it
(`catrina-engine molecule.xyz --basis dyall-v2z`); ORCA is only needed to *make* `.gbw` files (CATRINA reads
them itself).

### Files of other programs

Every calculation starts either from scratch (structure or SMILES) or from a calculation of another program:
Gaussian `.fchk`/`.chk`/`.log`/`.gjf`, GAMESS/Firefly `.log`/`.dat`/`.inp`, ORCA `.gbw`/`.out`/`.inp`/Molden,
Molden files of Psi4, Molpro, NWChem, Turbomole, CFOUR, Dalton, Molcas and PySCF, AIM `.wfx`/`.wfn`, and the
outputs of Psi4, NWChem, Molpro, Q-Chem, Dalton and Molcas. The geometry, charge and multiplicity are taken
from the file, and the orbitals (checked: orthonormal in the basis read) are the starting guess of
`catrina-scf` or the starting point of the QTAIM engine (`--import-mode orbitals|geometry`).
`catrina-convert file` says what a file holds; `catrina-geom file` analyses its geometry.

As AIMAll does from a WFX, CATRINA works directly on the wave function of these files:
`catrina-field plane|cube|points file.wfx --props rho,lap,elf,H,esp,...` writes density properties on planes,
grids or points (cube, VTK `.vtk/.vts/.vti` for ParaView, OpenDX `.dx`, XCrySDen `.xsf`, CSV, NumPy), using a
correlated density stored in a Gaussian fchk when there is one; `catrina-scf file.wfx --basis file` computes in
the basis of the file (`--no-scf`: its orbitals as they are), adding what the file lacks (GIAO shieldings, NICS,
induced currents), and `--wfx` writes WFX/WFN files back. Structures are also read from Z-matrices, POSCAR, CIF,
Quantum ESPRESSO, CASTEP, FHI-aims, GROMACS and more (ASE and Open Babel as fallbacks when installed).

### Magnetic properties

GIAO NMR shieldings, NICS at points and NICS_zz maps (`--nics`, `--nics-plane`), induced current densities
(planes, cubes, ring currents, open shells, scalar-relativistic), GIAO magnetizabilities, spin-spin couplings
(`--ssc`), hyperfine tensors (nonrelativistic UHF/UKS and four-component) and four-component g tensors.

## Starting

* From the menu or desktop icon, or `catrina` in a terminal (`catrina molecule.gbw` opens the run
  dialog with that file; `catrina results_folder` opens a result).
* Command-line engine: `catrina-engine molecule.gbw [options]`; `catrina-engine --help` lists them,
  `catrina-engine --self-test` runs the <!-- sync:selftest -->59<!-- /sync:selftest --> internal tests; `python -m pytest tests` runs the test suite (<!-- sync:tests -->892 tests in 132 files, 32 of them slow<!-- /sync:tests -->)
  (`--run-slow` adds the end-to-end and heavy-element tests). `python tools/h2_matrix.py --gbw validation/h2.gbw`
  runs every calculation CATRINA offers on one ORCA file and writes a pass/fail table (`matrix.md`).
* QTAIM basin integration as in AIMAll: `--qtaim-integration auto|proaim|promega1|promega5` (cheapest first; `auto`
  escalates only where the cheap algorithm fails its checks). Correlated methods are checked before the SCF:
  without `--post-hf-cas` the active space is chosen automatically, and methods that cannot run are reported at once.
* AIMAll-style programs: `catrina-qb file` (runs the analysis and opens the interface; `-nogui` keeps it headless),
  `catrina-studio` (the interface), `catrina-sum run` (writes the AIMAll-style `.sum` of a finished run),
  `catrina-ext run` (critical points, bond paths, angles), `catrina-int run` (atomic integration data) and
  `catrina-util` (convert/geom/gbw/examples). `catrina-engine` and `catrina-scf` started without arguments (a double
  click, or a remote window with a display) open the interface too.
* Output files: every run writes `<name>.log` (ORCA-style), `<name>.err` if something went wrong and `<name>.bibtex`;
  the engine writes `_electronic.log` (with the Dirac-Hartree-Fock output in PySCF's own format) and `_qtaim.log` in the
  layout of AIMAll's `.sum` file.
* Input files in the style of ORCA/Gaussian: `catrina-job h2.cin` (or `catrina h2.cin`, or Run ▸ Input file, Ctrl+I):
  `! PBE0 cc-pVDZ Opt` keywords, `%pal`/`%maxcore`/`%basis` (own `newgto` functions)/`%scf`/`%tddft`/`%qtaim` … blocks,
  `* xyz 0 1 … *` geometry, and `$new_job` (or `--Link1--`) to chain steps that read the previous geometry and orbitals.
  `catrina-job --example` prints one. Every SCF writes a checkpoint `<name>_<method>.cchk` (geometry, basis, orbitals,
  density) to restart from (`--guess-from x.cchk`, or the `.cchk` as the molecule); running an input again reuses the
  finished steps and continues an interrupted optimization from its last geometry.
* Clusters (Nibi, Miztli, any Slurm/LSF/PBS): `bash CATRINA_v1.0_cluster.sh --pack` builds `catrina-cluster/`
  (its own Python, libraries and native binaries; no root, no modules); a job script runs `catrina h2.cin > h2.log`
  (examples for Miztli and Nibi inside), or submit with
  `catrina-submit h2.cin` or `catrina-submit --cluster nibi --account def-pi --cores 16 --memory 64GB --time 24:00:00 --
  catrina-engine mol.gbw`. Every program takes `--nprocs N --memory 16GB`; Run ▸ CATRINA on a cluster writes all the
  commands. At the time limit the results are copied back and the job can be submitted again to continue.
* Own SCF, properties and spectra without the 4c engine: `catrina-scf structure.xyz [options]` (`--help`).
* Worked examples of every calculation: `catrina-examples list` / `catrina-examples run iqa-qtaim`, or
  Help ▸ Examples gallery (F2) in the GUI; the manual's Part “Worked examples” shows each one with its real output.
* Correlation on every reference and Hamiltonian (NR, sfX2C, DKH1–DKH5, ZORA; X2C/ZORA spin–orbit; Dirac–Coulomb–
  Gaunt/Breit): `catrina-scf mol.xyz --method rhf --hamiltonian dkh3 --correlation mp2,mp4,acpf,ccsd(t),casscf,nevpt2
  --cas 4,4`. Methods: MP2, SCS/SOS-MP2, MP2.5, MP3, MP4(DQ/SDQ/SDTQ), CISD(+Q), LCCD, LCCSD/CEPA(0), CEPA(1),
  CEPA(3), ACPF, AQCC, CCD, QCISD(T), CCSD(T), BCCD(T), CCSDT, CCSDT(Q), CCSDTQ, FCI, heat-bath CI, CASCI, CASSCF,
  NEVPT2, CASPT2, MRCISD(+Q), DMRG; double hybrids (B2PLYP, B2GP-PLYP, mPW2PLYP, PBE0-DH, PBE-QIDH). Each result
  reports the static and dynamic correlation indices I_ND and I_D and the T1/D1/D2/M diagnostics.
* Benchmark matrices: `catrina-benchmark --dimer Au,Au --distances 2.2:3.4:0.1 --hamiltonians nr,sfx2c1e,x2c1e,dc
  --methods hf,mp2,ccsd(t),casscf,nevpt2 --cas 2,2 --basis "dyall-v2z" --contraction both` runs every Hamiltonian ×
  method × basis (contracted and decontracted) along the curve, here or as LSF/Slurm/PBS jobs, and reports R_e, D_e,
  ω_e and the static/dynamic decomposition of bond formation and breaking.
* Induced current densities (GIAO; RHF/RKS/UHF/UKS; scalar-relativistic option) on any plane (three points, two
  vectors, atoms) or in a cube, with animations; `catrina-field` integrates, takes fluxes and combines planes and
  cubes (+ − × ÷), and writes VTK for ParaView.
* Interacting quantum atoms (nonrelativistic): `catrina-scf water.xyz --method rhf --iqa qtaim` gives atomic
  self energies and pair interaction energies (HF, Kohn–Sham, FCI/CASSCF/CCSD/MP2 densities). Relativistic IQA is
  not implemented and is refused.

## Folders

For `molecule.gbw` CATRINA writes, next to it:

| folder | contents |
| --- | --- |
| `molecule_calc/` | the four-component SCF and other caches (reused by later runs, never recomputed) |
| `molecule_catrina_v1.0.0_artifacts/` | results: molecular graph, critical points, atomic properties, maps, cubes, logs |
| `…/images/` | every figure you save from the interface |
| `molecule_catrina_logs/` | the full log of each run |

## Requirements

Python 3.10–3.13; numpy, scipy, pyscf ≥ 2.5 (≥ 2.15 on Windows), zquatev, h5py, psutil,
threadpoolctl, matplotlib ≥ 3.7, PySide6-Essentials ≥ 6.5, scikit-image, RDKit (all installed by the
installer); optional: CuPy (`pip install catrina[gpu]`). No OpenGL is needed. 8 GB of RAM are enough
for small molecules; heavy-element molecules with large basis sets need more.

## How to cite

Please cite the software release:

> Rosas, S., & Anderson, J. S. (2026). *CATRINA: Chemical Atoms via Topology—Relativistic Integration and
> Numerical Analysis* (Version 1.0.0) [Computer software].

No journal article about CATRINA has been published yet. An earlier version of this file suggested a
reference "J. Chem. Theory Comput. 21(24), 12508"; that page belongs to a different article (Barrera et al.,
DOI 10.1021/acs.jctc.5c00849) and the reference was withdrawn. A software DOI (e.g. Zenodo, metadata in
`.zenodo.json`) and the article reference will be added when they exist. The author list must be confirmed
by the authors before a public release.

BibTeX of the software and of the programs CATRINA is built on (PySCF, libcint, Libxc, zquatev, …):
`CITATION.bib`, Help ▸ How to cite.

## License

CATRINA is distributed under the BSD 3-Clause License (`LICENSE`). Its dependencies keep their own
licenses, listed with versions in `THIRD_PARTY_LICENSES.md`; the optional DMRG backend block2 is
GPL-3.0 and is not installed by default.

## Documentation

`docs/CATRINA_manual.pdf` (also under Help ▸ User manual, <!-- sync:pages -->564<!-- /sync:pages --> pages): Part I, the program
and its interface; Part II, the theory of everything CATRINA computes (units, the molecular
Hamiltonian, the Dirac equation and the DCB Hamiltonian, X2C/DKH2/ZORA, basis sets, HF/DHF and
MMF-X2C, MP2/CI/CC, correlated relativistic QTAIM, the density and energy densities, critical points, basins and their integration,
atomic properties, bond descriptors, the Laplacian, plane maps and cubes, numerical control), each
with worked examples on water; Part III, reference (every tabulated quantity, the files, every engine
option, generated from the code); appendix, the engine reference of revision 118.2.2.
`docs/tools/make_reference.py` regenerates the reference chapters.
