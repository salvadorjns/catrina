# CATRINA_FRONTIER_RESEARCH_REGISTER

> **Status note (2026-12-02).** This register records the research done before the CATRINA 1.0 implementation work. Its findings about external programs remain valid; its statements about CATRINA itself were updated in place on 2026-12-02 (licence chosen: BSD-3-Clause; own SCF path implemented, ORCA optional; density descriptors implemented). The current state of CATRINA is `SUBSYSTEMS_STATUS.md`.

Deliverable B of the *CATRINA Frontier Research & Development Blueprint*.

* **Date:** 2026-12-01.
* **Machine-readable register:** `research_register.json` (schema `catrina-research-register-v1`, 97 entries). It holds the URL, DOI, version, licence, status, notes and CATRINA relevance of each entry.
* **This document:** summarizes the register and adds the three evaluations requested:
  * density-analysis programs (§3);
  * reusable GPU/HPC/integral/tensor components (§4);
  * VTK/ParaView for visualization (§5).

Nothing here is an implementation decision. Recommendations are inputs to D (architecture) and F (roadmap).

## 1. How the references were checked

| Method | Used for |
|---|---|
| Web search, then reading the result page | Official pages, manuals, articles (title, authors, DOI, version) |
| PyPI metadata (`pypi.org/pypi/<pkg>/json`) | Current version and declared licence of Python packages |
| Shallow `git clone` of the public repository | `LICENSE`/`COPYING` text and date of the last commit |
| Installing the library and querying it | Basis Set Exchange 0.12 (basis-family coverage, formats, licence) |
| Running a prototype | VTK 9.7.2 headless rendering (§5) |

**Access limits of this session:**
* The shell reaches only package registries and GitHub.
* Web pages are read only after a search returns them.
* Some sites refused automated access: robots rules, a browser check on PMC, a redirect loop on sobereva.com.

Those entries are marked `PARTIAL` with the reason, not `VERIFIED`.

### Verification result for the 89 blueprint references (plus 8 added)

| Status | Count | Meaning |
|---|---|---|
| `VERIFIED` | 53 | URL/DOI and metadata confirmed. |
| `VERIFIED-CORRECTED` | 12 | The blueprint's URL, DOI or date was wrong; the corrected one is confirmed. |
| `PARTIAL` | 15 | Exists, but part of the metadata or content could not be confirmed. |
| `RESEARCH-LINE` | 14 | A topic, not a single reference. |
| `NOT-CHECKED` | 2 | Bader 1990 and molssi.org: well known, not re-checked. |
| `UNVERIFIED` | 1 | Kitware "solutions/scientific" page not found. |

### Corrections to the blueprint bibliography

| # | Blueprint | Correction |
|---|---|---|
| 3 | `diracprogram.org/doc/release-25/manual/molecule_and_basis/basis.html` | No `manual/` component: `diracprogram.org/doc/<release>/molecule_and_basis/basis.html`. The current release is **DIRAC26** (2026-02-25), so cite `doc/release-26/`. |
| 5, 6 | `pyscf.org/quickstart`, `pyscf.org/user/scf` | `pyscf.org/quickstart.html`, `pyscf.org/user/scf.html`. |
| 12 / 27 | Chronus Quantum 1.0, DOI 10.1063/5.0356458 | The title exists (Hammes-Schiffer group list), but **the DOI could not be confirmed** by any index (exact-DOI search: no hit). Do not cite the DOI until confirmed. |
| 29 | GPU4PySCF DOI `10.1021/acs.jpcafh.4c05876` | **`10.1021/acs.jpca.4c05876`**: R. Li, Q. Sun, X. Zhang, G. K.-L. Chan, J. Phys. Chem. A 129, 1459 (2025). |
| 33 | `umsyar.com/multiwfn/overview.html` | Not found. Official: `sobereva.com/multiwfn/overview.html`. |
| 41 | Becke & Edgecombe "(1989)" | **1990**: J. Chem. Phys. 92, 5397, doi:10.1063/1.458517. |
| 45 | Multiwfn quick start on `wiki.srce.hr` | Not found. Official: `sobereva.com/multiwfn/misc/Multiwfn quick start.pdf` (updated 2026-11-04). |
| 51 | `github.com/devangelista/tblis` | Does not exist. Use **`github.com/MatthewsResearchGroup/tblis`** (BSD-3-Clause). |
| 57 | `kitware.github.io/vtk-website/solutions/scientific.html` | Not found. Use `docs.vtk.org` and `vtk.org`. |
| 71 | `cmbi.umcn.nl/molden/` | Not found. Current site: `theochem.ru.nl/molden/`. |
| 73 | `wiki.fysik.dtu.dk/ase/` | Moved to `docs.ase-lib.org`. |
| 74 | `qcarchive.molssi.org` | Docs are at `docs.qcarchive.molssi.org`. |
| 76 | `fair4rs.org` | Not found. FAIR4RS = Barker et al., *Sci. Data* 9, 622 (2022), doi:10.1038/s41597-022-01710-x. |

### Still open: confirm before citing formally

* Volume and article numbers stated in the blueprint:
  * JCP 163, 144116 (Dyall s-block 5Z; DOI confirmed);
  * JCP 161, 082503 (Multiwfn 2024; DOI, volume and issue confirmed).
* Authors of SAP-X2C and of the RPF basis papers. DOIs confirmed; author lists not retrieved.
* Contents of the DIRAC features page. It is named by the official DIRAC26 announcement but was not readable from here.

## 2. Primary references added by this research

* **4c QED:** K. Sunaga, M. Salman, T. Saue, *4-component relativistic Hamiltonian with effective QED potentials for molecular calculations*, J. Chem. Phys. (2022), doi:10.1063/5.0116140 (arXiv:2207.14101). DIRAC tutorial `doc/master/tutorials/qed/effqed.html`.
* **Excited-state picture change:** Konecny et al., J. Phys. Chem. A (2023), doi:10.1021/acs.jpca.2c08307. 2c TDDFT with amfX2C-type corrections, the natural follow-on to CATRINA's amfX2C.
* **SAP-X2C:** doi:10.1021/acs.jctc.6c00032 (2026). Follow-up comparing it with SNSO: arXiv:2607.03814. Both are relevant to the SNSO/mSNSO item of blueprint §4.4.
* **Relativistic basis sets:**
  * Reitsma, Prinsen, Polet, Borschevsky, Dyall, *Relativistic quintuple-zeta basis sets for the s block*, JCP, doi:10.1063/5.0297009.
  * RPF-2Z/3Z s/p-block, doi:10.1021/acs.jctc.4c01211, and the d-block follow-up (PMC12392452).
* **Density-analysis programs:**
  * T. Lu, JCP 161 (2024), doi:10.1063/5.0216272.
  * Lu & Chen, J. Comput. Chem. 33, 580 (2012), mandatory citation per the Multiwfn licence.
  * Kozlowski & Pilmé, J. Comput. Chem. 32, 3207 (2011).
  * Chevreau & Pilmé, J. Comput. Chem. (2023), doi:10.1002/jcc.27105.
* **IQA:** Blanco, Martín Pendás, Francisco, JCTC 1, 1096 (2005); review *Molecules* 25, 4028 (2020), doi:10.3390/molecules25174028.
* **Review:** Koch et al., Chem. Rev. (2024), doi:10.1021/acs.chemrev.4c00297. Covers QTAIM, LDMs and NG-QTAIM; does not cover ELF or NCI.

### Basis Set Exchange coverage (measured with the installed library)

Library version 0.12, BSD-3-Clause, 776 basis sets, 29 writer formats including ORCA, Molpro, Dalton, CFOUR, BDF and QCSchema.

| Family | Coverage |
|---|---|
| Dyall (v/cv/ae/aae/acv…, 2z–5z) | dyall-v2z and dyall-ae4z: 118 elements (H–Og); dyall-v5z: 50 elements |
| ANO-RCC (MB, VDZ … VQZP) | 96 elements |
| cc-pVnZ-X2C, cc-pwCVnZ-X2C | e.g. cc-pVTZ-X2C: 38 elements (K onward) |
| cc-pVnZ-DK | present, including 5Z |
| Karlsruhe x2c-*all | x2c-TZVPall: 86 elements |
| SARC-DKH2/ZORA, SARC2 | e.g. SARC-DKH2: 45 elements (La–Lr) |
| dhf-* | with scalar ECPs |
| Stuttgart | present |
| CRENB | present |
| **RPF (relativistic prolapse-free)** | **not present** |
| ccECP | **not present** |

Conclusion for §5 of the blueprint: a basis registry can rest on the BSE library (offline, permissive licence) for metadata and format conversion. RPF and other missing families would need their own importer from the authors' supplementary data.

### Open research items (no primary literature found)

* **Relativistic IQA** (4c/2c, with small-component and Breit two-electron terms). Updated 2026-12-03:
  * A limited commercial implementation exists: [ADF/AMS 2026.1](https://www.scm.com/doc.2026/ADF/Input/Bond_energy_analysis.html) computes IQA with **scalar ZORA**, **interatomic terms only** "due to gauge dependence with ZORA", and refuses spin–orbit. Its 2026.1 tutorial still says IQA works only with `Relativity None`; the official example switches ZORA off "because the intra-atomic kinetic energy term is gauge-dependent". No peer-reviewed derivation was found.
  * No general and validated formulation was found that covers self energies and intra/interatomic terms with 4c Dirac–Coulomb–Breit, no-pair projection and correlated spinor RDMs.
  * Relativistic *basin* definitions are a separate line (Cioslowski–Karwowski 2001; SR-ZORA, Anderson–Ayers 2011; modified Dirac equation, Zapata-Escobar–Maldonado 2025–2026). They define atoms, not IQA energies.
  * CATRINA implements **nonrelativistic** IQA (`catrina.iqa`, `catrina-scf --iqa`) and keeps relativistic IQA fail-closed. A separate research report (Claude Doc, 2026-12-03) derives what a ZORA, X2C and 4c IQA would need.
* **Relativistic ELF/LOL.**
  * Pilmé's two-component ELF programs (SODFT densities, available on request, last updated 2012) are the only tool found.
  * CATRINA's spin-polarized noncollinear ELF has no external cross-check yet.
* **TREXIO for spinors.** BSD-3 and active (v2.6.1). Its format specification was not shown to cover complex four-component spinors, so CATRINA must not export relativistic wavefunctions to TREXIO until this is confirmed.

## 3. Density-analysis programs: what CATRINA should learn (blueprint §11)

None of the three programs analyses a four-component density. Multiwfn's support for two-component/complex wavefunctions could not be confirmed (`UNKNOWN`). They are references for **scope, definitions and cross-checks on non-relativistic or scalar densities**, not substitutes.

| Capability | Multiwfn 3.8 | TopChem2 5.01 | AIMAll 19.10.12 | CATRINA 1.0 (2026-12-02) |
|---|---|---|---|---|
| QTAIM CPs, bond paths, rings/cages | yes | yes (bond paths in to-do) | yes | yes, certified (4c) |
| Basin integration | grid; several partitions | grid (Voronoi and others), OpenMP | several independent algorithms | IAS-first meshes, rays, grid audit |
| LI/DI | yes; Fermi/Coulomb holes | yes; **Müller approximation** for correlated | yes | **exact 2-RDM** (correlated), Müller as comparison |
| IQA | no (other EDA schemes) | no | yes (HF, LSDA, B3LYP, M06-2X) | nonrelativistic: HF, KS (amalgamated xc), FCI/CASSCF/CCSD/MP2 RDMs; QTAIM or Becke atoms. Relativistic: fail-closed |
| ELF/LOL topology and basins | yes | ELF yes (incl. degenerate attractors); LOL to-do | — | ELF field (incl. spin-polarized), ELF topology and basins; LOL field |
| NCI / RDG / IRI / IGM(H) / DORI | yes | NCI (1D/2D/3D) | NCI plots | NCI/RDG, IRI, IGMH (no DORI) |
| ESP (MESP) and surface analysis | yes, extensive | MESP grids | — | ESP on grids and planes (no surface analysis) |
| Fukui / dual descriptor / CDFT | yes | yes (Koopmans, Fukui-weighted) | — | Fukui f+/f-/f0 and dual descriptor (finite difference, own SCF) |
| Charges | ~12 schemes (Hirshfeld-I, ADCH, CM5, RESP, …) | QTAIM | QTAIM | QTAIM, Hirshfeld, IAO, fuzzy Becke |
| Bond orders, multicentre, aromaticity | very extensive | CVB index | DI | LI/DI, I_ring, MCI, PDI, FLU, HOMA |
| Excited-state analysis (hole–electron, NTO, transition density) | yes | — | — | state densities; EOM-CCSD transition 1-RDMs |
| Spectra, DOS | yes | — | — | UV-Vis/IR/Raman (Plot Studio); no DOS |
| Input | wfn/wfx/fch/molden/mwfn, cube, many outputs | WFN/WFX, cube (incl. DIRAC) | wfn/wfx/fchk | own SCF states (XYZ/MOL/SDF/PDB/SMILES), ORCA .gbw/JSON (optional) |
| Licence | free; redistribution allowed; citation required | binary only, non-profit, no modification | commercial | BSD-3-Clause |

### What to adopt

1. **Definitions and test cases, not code.**
   * TopChem2 and AIMAll forbid copying or modification.
   * Multiwfn allows redistribution, but its Fortran code base and the four-component nature of CATRINA's densities make re-use impractical.
   * Each descriptor that CATRINA adds must therefore cite its primary paper:
     * NCI: Johnson 2010;
     * ELF: Becke–Edgecombe 1990 and Silvi–Savin 1994;
     * Fukui and dual descriptor: Geerlings et al., Chem. Rev. 2003;
     * MESP: Suresh et al., WIREs 2022.
2. **Cross-validation through files.**
   * CATRINA already writes WFX and cube files.
   * On a nonrelativistic or scalar density (ORCA NR source, or the X2C large-component density), CATRINA's ρ-based descriptors can be compared point by point and basin by basin with Multiwfn (free) and TopChem2 (free, non-profit). This is the external-benchmark dimension of blueprint §17.
   * Correlated LI/DI cannot be compared like this: TopChem2 uses the Müller approximation, and WFX carries no 2-RDM.
3. **Priorities that the comparison exposes**, ordered by value for a relativistic analysis code:
   1. ESP and electric field (needed by many descriptors and by IQA electrostatics);
   2. NCI/RDG/IGM (density-only; extends directly to 4c ρ, ∇ρ and the Hessian, which CATRINA already evaluates);
   3. ELF/LOL topology and basins (CATRINA has the field but no topology);
   4. Fukui functions from N±1 calculations (needs ORCA inputs for the ions);
   5. multicentre indices from the exact 2-RDM (Ponec-type; CATRINA has 2-RDMs, which the others approximate).
4. **What CATRINA does better** and must keep:
   * exact correlated pair densities;
   * four-component densities with picture-change control;
   * certified basin integration;
   * spin magnetization for noncollinear states.

## 4. Reusable computational components (blueprint §6, §14): evaluation

| Component | Version / activity | Licence | Relativistic content | Hardware | Assessment for CATRINA |
|---|---|---|---|---|---|
| **libcint** | last commit 2026-11-01 | Apache-2.0 | spinor, Gaunt/Breit, GIAO, derivatives | CPU | **Keep.** Already the integral engine through PySCF; covers every operator CATRINA uses. |
| qcint | — | GPL-3.0 | as libcint | CPU, SIMD | Licence-incompatible with a permissive CATRINA licence. |
| **Libint** | 2026-11-23 | LGPL-3.0 (library), GPL-3.0 (generator) | no spinor integrals | CPU | Not needed. Re-implementing CATRINA's 4c integrals on it would duplicate libcint. |
| **LibintX** | 2025-09-28 | LGPL-3.0 | no | GPU | Possible later for GPU Coulomb ERIs, but no spinor/Breit integrals. |
| **Simint** | 2022-04-14 (inactive) | BSD-3 | no | CPU, vectorized | Not recommended (inactive). |
| libgrpp | (catalog) | MIT | GRPP with spin–orbit | CPU | Candidate for the ECP/GRPP item of §5.1 if ECP support is ever added. |
| Libecpint | (catalog) | MIT | scalar ECP | CPU | As above. |
| **GPU4PySCF** | 1.9.3, 2026-11-30 | Apache-2.0 | **none** (no DHF, X2C or GHF) | NVIDIA CUDA 11/12 only | Useful only for nonrelativistic/scalar reference SCF and DFT if CATRINA adds an in-house NR path (§4.1). It cannot accelerate the 4c core. |
| **cuEST** | 0.1.0–0.2.1 | **proprietary** NVIDIA SLA, NVIDIA hardware only | none stated | NVIDIA | Not adoptable as a required component: proprietary and NVIDIA-only (the blueprint forbids NVIDIA-only). At most an optional plug-in. |
| CuPy | 14.2.0 | MIT | — | NVIDIA (ROCm builds exist upstream) | **Keep** for the existing optional dense-product path. |
| **TBLIS** | 2025-11-21 | BSD-3 | — | CPU | Candidate for correlated-method contractions (complex support must be checked). |
| **TiledArray** | 2026-11-22 | GPL-3.0 | — | distributed, GPU | Licence and C++/MADNESS stack too heavy for CATRINA's Python core. Only relevant for a future distributed back end. |
| opt_einsum / cotengra | 3.4.0 / 0.8.4 | MIT / Apache-2.0 | — | CPU/GPU via backends | **Recommended:** contraction-path planning for the existing numpy/einsum code. |
| block2 | 0.5.4 | **GPL-3.0-only** | complex general-spin DMRG (used) | CPU | In use as an optional dependency. Licence question below. |
| QCMaquis | (catalog) | BSD-3 | relativistic DMRG exists in the literature | CPU | Permissive alternative to block2 if the licence question requires one. |
| Libxc | (catalog) | MPL-2.0 | — | CPU | Used (through PySCF) by CATRINA's own Kohn–Sham SCF. |

**Licence finding (resolved 2026-12-01).** CATRINA is distributed under **BSD-3-Clause** (`LICENSE`).
* block2 (GPL-3.0-only) stays a separate optional package (`pip install catrina[dmrg]`), installed by the user and
  imported at run time; it is not shipped with CATRINA. A wheelhouse built with the `dmrg` extra contains GPL
  software and must be distributed under its terms (see `THIRD_PARTY_LICENSES.md`).
* TiledArray and qcint (GPL) are not used.
* This is not legal advice.

**Conclusion.** No existing GPU or integral library provides four-component spinor/Breit integrals or 4c Fock builds. The blueprint's "avoid reinventing" goal is met by:
* keeping libcint/PySCF for integrals;
* adding contraction planning (opt_einsum/cotengra);
* using GPU4PySCF only for an optional nonrelativistic reference path.

GPU acceleration of the 4c core would be CATRINA's own work and must be validated against the CPU path (blueprint §6).

## 5. VTK / ParaView for visualization (blueprint §18)

**Evidence: prototype run in this session** (`evidence/vtk_probe.py`, `evidence/vtk_probe.png`). VTK 9.7.2 from PyPI ran on CATRINA's water cubes (ρ and ELF) with headless EGL rendering and no display:

| Step | Result |
|---|---|
| Flying-edges isosurface of ρ = 0.05 au | 3 644 triangles, < 0.3 s |
| Probe colouring of the isosurface by ELF | worked |
| GPU-less volume rendering of ρ | worked |
| Scalar bar | worked |
| PNG and glTF export | worked |
| Render time | 0.96 s at 1200×600 |

The image shows the pipeline works; camera and transfer functions were not tuned.

**Fit to the blueprint:**

| Need (§18) | VTK / ParaView |
|---|---|
| Scalar fields, isosurfaces, clipping, slices, contours | native (flying edges, cutters, contour filters) |
| Vector fields, streamlines (gradient paths, ∇L) | native (stream tracer) |
| Tensor fields (Hessian of ρ, stress tensors) | native (tensor glyphs, hyperstreamlines) |
| Volume rendering | native (CPU/GPU ray casting, OSPRay/ANARI in ParaView 6.1) |
| Large datasets, in situ | ParaView Catalyst; VTK.wasm and trame for web |
| Scene interoperability | glTF export (tested), USD export (ParaView 6.1) |
| Qt integration | `QVTKRenderWindowInteractor`; pyvistaqt supports PySide6 through QtPy |
| Licence | VTK BSD-3, ParaView BSD-3, PyVista MIT |

**Risks:**

* **OpenGL dependency.** CATRINA's current QPainter renderer was chosen to run on machines without OpenGL. VTK needs OpenGL or EGL (it worked here with EGL), and remote/old Windows machines may lack a usable driver.
  * *Proposal for D:* keep the QPainter view as the fallback and add a VTK view when an OpenGL context is available.
* **Size.** VTK adds about 100 MB to the installation.
* **Version coupling.** VTK, PySide6 and Qt must match. The VTK forum reports PySide6 6.10 issues on macOS.
* **Units.** Cube orientation and units must be handled explicitly (blueprint item 70). The prototype assumed an axis-aligned grid, which is true for CATRINA's cubes.

**Recommendation for D:**
* VTK through PyVista/pyvistaqt as the 3D field engine (isosurfaces, volumes, streamlines, tensor glyphs, glTF export).
* ParaView as an external target: export `.vti`/`.vtp` files and Catalyst scripts for large datasets, not embedded in the application.
* Matplotlib remains the publication 2D engine. Plotly or Vega-Lite only if interactive web reports are wanted.

## 6. Decisions (resolved)

1. **Licence:** BSD-3-Clause (2026-12-01).
2. **Visualization stack:** own QPainter viewer kept as the OpenGL-free fallback, plus an optional VTK viewer
   (`catrina-view`, Tools ▸ VTK viewer).
3. **Own nonrelativistic/scalar SCF path:** implemented (`catrina.scf_native`, `catrina-scf`); ORCA is optional.

## 7. Sources consulted in this session (selection; full list in `research_register.json`)

* DIRAC26 announcement: https://groups.google.com/g/dirac-users/c/fCNAibhpXPE
* ORCA 6.0 relativistic manual: https://www.faccts.de/docs/orca/6.0/manual/contents/typical/relativistic.html
* GPU4PySCF docs: https://pyscf.org/user/gpu.html ; article: https://pubs.acs.org/doi/10.1021/acs.jpca.4c05876
* cuEST docs and licence: https://docs.nvidia.com/cuda/cuest/ , https://docs.nvidia.com/cuda/cuest/license.html
* TopChem2: https://www.lct.jussieu.fr/pagesperso/pilme/topchempage.html ; 2c-ELF: https://www.lct.jussieu.fr/pagesperso/pilme/2c.html
* AIMAll features: https://www.aim.tkgristmill.com/features.html
* Multiwfn: http://sobereva.com/multiwfn/ ; quick start (2023 copy): https://glab.cchem.berkeley.edu/mgcf/Multiwfn_quick_start.pdf
* Chem. Rev. 2024 review: https://par.nsf.gov/servlets/purl/10563618
* ReLibQC catalog: https://github.com/ReLibQC/catalog
* ParaView 6.1.0 release notes: https://www.kitware.com/paraview-6-1-0-release-notes/
* pyvistaqt: https://qt.pyvista.org/usage.html
* Effective QED (DIRAC): https://diracprogram.org/doc/master/tutorials/qed/effqed.html
* SAP-X2C: https://pubs.acs.org/doi/10.1021/acs.jctc.6c00032
* Konecny et al. 2023: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9923756/
* Dyall s-block 5Z: https://arxiv.org/html/2508.12144v2
* RPF basis sets: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11603607/
