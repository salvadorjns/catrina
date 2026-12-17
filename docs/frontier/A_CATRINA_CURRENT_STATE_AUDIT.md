# CATRINA_CURRENT_STATE_AUDIT — HISTORICAL BASELINE (git 6389290)

> **Superseded.** This audit describes the repository at commit 6389290, before the native set-up, the own SCF
> programs, the test suite and the later families existed. The current inventory is `SUBSYSTEMS_STATUS.md`;
> this file is kept unchanged below as the baseline the later work is measured against.

Deliverable A of the *CATRINA Frontier Research & Development Blueprint*.

* **Repository:** `catrina` 1.0.0, git `6389290` (5 commits, clean working tree at audit time).
* **Date:** 2026-12-01.
* **Auditor:** Claude (AI agent), working on the repository it has been developing.
* **Method:** static inspection (file inventory, AST of the engine, the argument parser, and greps for every blueprint capability), plus runs in this audit session and in the preceding development session (§4). Every status below cites the evidence it rests on.
* **No code was changed for this audit.**

Status vocabulary (blueprint §3):

| Status | Meaning |
|---|---|
| `IMPLEMENTED-VERIFIED` | Code exists **and** an automated or recorded test checks it against an independent reference. |
| `IMPLEMENTED-PARTIAL` | Exists, but with a documented gap in scope or verification. |
| `BROKEN` | Exists but fails. |
| `NOT-IMPLEMENTED` | No code. |
| `NOT-APPLICABLE` | Outside CATRINA's design. |
| `UNKNOWN` | Could not be established in this audit. |

---

## 1. Inventory

148 tracked files. Python accounts for 94 768 lines, and 82 276 of them are in a single module.

| Area | Files | Content |
|---|---|---|
| `src/catrina/engine/core.py` | 1 | The engine: ORCA import, 4c DHF, X2C decoupling, density/field evaluation, QTAIM topology, basins, properties, correlated-state driver, analysis server, CLI. **82 276 lines, 1 257 functions (889 top-level), 26 classes.** |
| `src/catrina/engine/correlated.py` | 1 (825 lines) | Spinor Hamiltonian and DCB integrals; PySCF single-reference driver (MP2/CISD/CCSD/CCSD(T)); RDM utilities; sharing indices. |
| `src/catrina/engine/gasci.py` | 1 (502) | GAS-CI determinant engine (numba with pure-Python fallback), Davidson solver. |
| `src/catrina/engine/mcscf4c.py` | 1 (234) | Four-component CASSCF (minimax). |
| `src/catrina/engine/dmrg4c.py` | 1 (113) | block2 relativistic DMRG wrapper. |
| `src/catrina/engine/amfx2c.py` | 1 (345) | X2C-1e, AMFI, X2CAMF, amfX2C, eamfX2C. |
| `src/catrina/gui/` | 18 | PySide6 desktop application (QPainter 3D, without OpenGL); run/generate dialogs; maps; isosurfaces; tables; builder. |
| `src/catrina/*.py` | 15 | `jobs` (engine command lines), `results` (loader), `catalog` (table properties), `helptext`, `plotting`, `planeio`, `orca` (ORCA input generation), `hardware`, `accel` (GPU), `analysis` (server client), `citation`, `diagnose`. |
| `docs/` | 51 | LaTeX manual (214 pp.); theory chapters 00–16 and 11b; generated CLI/catalog references; figures; embedded engine reference PDF (v118.2.2). |
| `validation/` | 6 | Definition of the 23-molecule suite with criteria A–J; input generator; checker; LaTeX report; synthetic orca_2json export from PySCF. |
| `tools/` | 5 | Independent QTAIM reference integrators (Lebedev/PROMEGA rays, axisymmetric IAS, Oh wedge) and an ORCA bohr-factor check. |
| `tests/tools/` | 1 | PySCF → ORCA-JSON converter used to build test inputs. |
| `installer/` | 4 + wheel | Linux shell installer, Windows bootstrap and setup, uninstaller, bundled zquatev wheel for Windows. |
| `examples/` | 22 | Screenshots and water maps. |

No CI configuration exists (`.github/` or equivalent). No pytest suite exists: `tests/` holds only a converter tool.

## 2. Architecture and data flow

```
ORCA .gbw ──orca_2json──► geometry, basis, MOs ("source": NR, ZORA, DKH2, X2C)
     │                          │ orbital transfer / guess (AO mapping, phase graph)
     ▼                          ▼
 PySCF molecule (finite Gaussian nucleus, c = 137.0359895) ──► 4c DHF (DC | DCG | DCB)
     Kramers-restricted (zquatev) or unrestricted; open-shell ladder; no-pair stability;
     kinetic-balance test; persistent DCB cache with hashed identity
     ▼
 MMF-X2C decoupling U ──► positive-energy 4c density (picture-change-consistent)
     ▼
 PhysicalDensity4C: ρ, ∇ρ, ∇²ρ, Hessian, G, K, V, H, ELF, m(r)   [CPU or CuPy]
     ▼
 QTAIM: CP search ─► molecular graph ─► IAS-first basins (+ PROAIM rays, grid audit)
        ─► atomic properties, LI/DI, multipoles, magnetization ─► gates and certificates
     ▼
 optional states: correlated (RDM-based), excited levels, 2c Hamiltonians
     ▼
 artifacts/ (CSV, JSON, manifests, maps, WFX/Molden) ──► GUI (results loader, analysis server)
```

* **Process model.** The GUI never computes. It launches `catrina-engine` processes (`jobs.py`) and an HTTP analysis server per molecule (`analysis.py` ↔ `core.py`).
* **Configuration.** One argparse namespace with 1 169 options and 1 388 `DEFAULTS` keys. 874 options have no help text.
* **State identity.** SHA-256 hashes of inputs, basis, Hamiltonian and source text of critical functions select caches (`dcb_cache_*`, `qtaim_input_cache_*`, checkpoints).
* **Platforms.** Linux and Windows 10/11 (native; validated on Windows binaries). macOS is not packaged.

## 3. Runtime and dependencies

* **Audit environment:** Python 3.13.18, numpy 2.5.3, scipy 1.18.1, PySCF 2.15.0, numba 0.68.1, h5py 3.16.0, zquatev 0.2.2, block2 (pyblock2), PySide6 6.12.0, RDKit 2026.09.2, scikit-image 0.26.0, pytest 9.1.1.
* **Not present:** ORCA, CUDA GPU, CuPy, Hypothesis.
* **Hardware:** 2 CPU cores, 7 GB RAM.
* **Declared dependencies** (`pyproject.toml`):
  * required: numpy, scipy, PySCF, zquatev, h5py, psutil, threadpoolctl, matplotlib, PySide6-Essentials, scikit-image, RDKit, numba;
  * optional: `gpu` (CuPy), `dmrg` (block2).
* **External prerequisite:** ORCA (≥ 6.0, with `orca_2json`) for real inputs. Without it, inputs come from `validation/make_synthetic_export.py` or `tests/tools/pyscf_to_orca_json.py`.

## 4. Test baseline

| Test | How | Result | Recorded |
|---|---|---|---|
| Engine self-test (`--self-test`, 56 contracts, including RDM, multireference, analysis and trace-engine contracts) | Run in this audit | **56/56 PASS**; wall 8.8 s; peak RSS 677 MB | `tests/audit/selftest.out` |
| Python 3.10 syntax compile of all sources | Run (development session) | PASS | — |
| Analysis server on a correlated state (plane, cube, point, Laplacian CPs) | Run (development session), OH CASSCF | PASS | — |
| Water DHF + CIS/CASSCF/DMRG + 5 two-component Hamiltonians + QTAIM of each | Run (development session) | `PASS_INTERNAL_QC`, 26 min | `tests/h2o/run_exc.out` |
| OH ²Π, CASCI/CASSCF/MRCISD with 2 levels | Run (development session) | `PASS_INTERNAL_QC`, 12 min | `tests/corr/oh/run_lv.out` |
| H₂ at 1.6 Å, CIS/CASSCF/MRCISD with 2 levels | Run (development session) | `PASS_INTERNAL_QC`, 4 min | `tests/corr/h2s/run_lv.out` |
| Ar spin–orbit, 2c Hamiltonians vs 4c | Run (development session) | amfX2C 2p error 0.0 cm⁻¹ | `tests/amf/so_ar.out` |
| 23-molecule validation suite (criteria A–J) | **NOT RUN in this audit** (needs ORCA and hours to days for the heavy members) | Results of earlier engine revisions are in the engine reference appendix (v118.2.2) | — |
| AIMAll cross-check (criterion I) | **NOT RUN** (needs AIMAll `.sum` files) | — | — |
| GPU path | **NOT TESTED on hardware**; validated earlier with a NumPy stand-in for CuPy | — | manual §16 |
| Windows | Validated in an earlier session on Windows binaries (DHF of HF to 1e-13 Eₕ) | — | manual §16 |
| Reproducibility / determinism across runs | **NOT TESTED** systematically | — | — |
| GUI | Offscreen smoke checks only (state labels, tables); no automated GUI tests | — | — |

## 5. Capability matrix against the blueprint

### §4 Relativistic Hamiltonians

| Item | Status | Evidence / notes |
|---|---|---|
| Nonrelativistic reference (§4.1) | `IMPLEMENTED-PARTIAL` | ORCA NR source accepted (`--source-method NR`) and the analysis self-test uses an RHF density. The engine's own production branch is always 4c. There is no NR-vs-relativistic comparison workflow, and `--speed-of-light` exists without a validated NR-limit procedure. |
| 4c DC / DCG / DCB DHF (§4.2) | `IMPLEMENTED-VERIFIED` | `--dhf-interaction coulomb\|gaunt\|breit`; Gaunt/Breit spinor integrals reproduce PySCF J/K to 1e-15; DCB reference energy is a self-test. |
| Restricted (Kramers) / unrestricted / open shell (§4.2) | `IMPLEMENTED-VERIFIED` | RDHF via zquatev, unrestricted DHF, open-shell convergence ladder, no-pair stability, orientation check (OH, Al₃ in the engine reference). |
| Finite nucleus (§4.2) | `IMPLEMENTED-PARTIAL` | `--target-nuclear-model point\|gaussian` (PySCF Gaussian, Visscher–Dyall radii). Fermi model absent. The radius convention is recorded, but there is no comparison workflow. |
| Negative-energy handling, no-pair (§4.2) | `IMPLEMENTED-VERIFIED` | Positive-energy projection, retention defect gate, electron–positron rotations in CASSCF. |
| Effective QED (§4.2) | `NOT-IMPLEMENTED` | — |
| Scalar relativistic DKH / ZORA / SFX2C (§4.3) | `IMPLEMENTED-PARTIAL` | Only as the ORCA *source* (input generation and orbital transfer). They are not analysed as Hamiltonians in their own right, and CATRINA has no DKH or ZORA implementation. |
| X2C-1e, mmfX2C, amfX2C, eamfX2C (§4.4) | `IMPLEMENTED-VERIFIED` | MMF-X2C decoupling of the DHF state (density contract). The 2c comparison is checked against 4c (Ar, water; amfX2C atom energy is a self-test). |
| AMFI (§4.4) | `IMPLEMENTED-PARTIAL` | Breit–Pauli SOMF of one-centre densities added to X2C-1e. Verified only against the 4c spin–orbit splitting of Ar, not against DIRAC/AMFI output. |
| SNSO / mSNSO, local X2C / DLU (§4.4) | `NOT-IMPLEMENTED` | — |
| Spin-free vs spin-dependent X2C (§4.4) | `IMPLEMENTED-PARTIAL` | The Pauli split exists inside X2CAMF; there is no user-facing spin-free X2C state. |
| Hamiltonian comparison framework (§4.5) | `IMPLEMENTED-PARTIAL` | 2c-vs-4c comparison JSON plus optional QTAIM of each. There are no factorial designs, no NR→SR→SO→4c ladder and no compatibility refusal logic. |

### §5 Basis sets

| Item | Status | Evidence / notes |
|---|---|---|
| Basis families | `IMPLEMENTED-PARTIAL` | Basis is read from the ORCA `.gbw`. The Generate dialog lists Karlsruhe x2c, DKH-def2, SARC-DKH, cc-pVnZ-DK, cc-pwCVTZ-DK and ANO-RCC (DZP–QZP), all as ORCA built-ins. No Dyall or RPF families. |
| Basis metadata / registry / BSE (§5.2–5.3) | `NOT-IMPLEMENTED` | Only basis SHA-256 and `basis_audit.json`, `basis_quality.json`. |
| Linear dependence and kinetic balance | `IMPLEMENTED-VERIFIED` | Kinetic-balance test with primitive replacement (`--dhf-kinetic-balance`), overlap conditioning in the basis audit. |
| Basis visualization / recommendations / CBS (§5.3) | `NOT-IMPLEMENTED` | — |
| High angular momentum | `UNKNOWN` | Depends on libcint (supported). No systematic test above g. |

### §6 Integrals and numerics

| Item | Status | Evidence / notes |
|---|---|---|
| Integral engine | `IMPLEMENTED-VERIFIED` | libcint through PySCF, plus optional ORCA AO_PQRS export with audit. |
| Swappable engines, RI/Cholesky, out-of-core | `NOT-IMPLEMENTED` | Spinor integrals for correlation are in core (full n⁴). |
| Memory estimator / caps | `IMPLEMENTED-PARTIAL` | Correlation memory preflight (70 % of free memory); QTAIM resource policy and worker slots. No disk estimator. |
| HDF5 storage | `IMPLEMENTED-PARTIAL` | PySCF checkpoints (h5py). Results are JSON/CSV/NPZ. |
| GPU | `IMPLEMENTED-PARTIAL` | CuPy dense products with a double-precision self-test gate. Not tested on real hardware in this audit. |
| MPI / distributed tensors | `NOT-IMPLEMENTED` | Threads and process pools only. |

### §7 SCF engine

| Item | Status | Evidence / notes |
|---|---|---|
| DHF convergence tools (DIIS, damping, level shift, SOSCF, noise-floor acceptance, checkpoint restart) | `IMPLEMENTED-VERIFIED` | Options `--dhf-*`; engine reference campaign. |
| HF/KS (nonrelativistic, DFT) in CATRINA | `NOT-IMPLEMENTED` | Delegated to ORCA. |
| MOM / IMOM, fractional occupation | `IMPLEMENTED-PARTIAL` | IMOM inside the average-of-configuration reference only (OH validation). |
| Stability analysis | `IMPLEMENTED-PARTIAL` | No-pair electronic stability for open shells (following rounds). Closed-shell external stability is not exposed. |
| SCF certificate | `IMPLEMENTED-PARTIAL` | `dhf_*` JSON certificates. Not unified with the blueprint §17 dimensions. |
| SCF history plots | `NOT-IMPLEMENTED` | Log only. |

### §8 Correlation and RDMs

| Item | Status | Evidence / notes |
|---|---|---|
| MP2, CISD, CCSD, CCSD(T) (spinor, no-pair 4c) | `IMPLEMENTED-VERIFIED` | PySCF generalized solvers on CATRINA integrals; RDM self-test; H₂ (CCSD = FCI), water, CH₄. |
| CIS, CISD-CI, CASCI, MRCISD(+Q), FCI (GAS-CI) | `IMPLEMENTED-VERIFIED` | Self-test against PySCF `fci_dhf_slow` (3e-15) and against CISD; H₂, OH, water. |
| CASSCF 4c (minimax, state-averaged) | `IMPLEMENTED-VERIFIED` | Gradient vs finite differences (3e-9); all-active = FCI; OH, H₂, water. |
| DMRG (block2) | `IMPLEMENTED-VERIFIED` | Equal to GAS-CI to 4e-16 (self-test); water CAS(4,6). |
| RASSCF, CASPT2/NEVPT2, EOM-CC, Fock-space CC, KRCI, selected CI, higher CC | `NOT-IMPLEMENTED` | — |
| DFT functionals | `NOT-IMPLEMENTED` | — |
| 1-RDM / 2-RDM typed objects with diagnostics | `IMPLEMENTED-PARTIAL` | Hermiticity, traces, partial trace, natural occupations and N-representability indicators are all checked. Stored as arrays in a dict, not as a typed object. |
| Relaxed densities | `NOT-IMPLEMENTED` | Documented as unrelaxed. |
| Correlation diagnostics (T1, D1, natural occupations, +Q, CI weights) | `IMPLEMENTED-VERIFIED` | Summary JSON. Orbital entanglement absent. |
| No silent fallback to HF | `IMPLEMENTED-VERIFIED` | The run fails if a requested method/RDM is unavailable (e.g. DMRG without block2). |

### §9 Properties and spectroscopy

| Item | Status | Evidence / notes |
|---|---|---|
| Atomic dipoles and quadrupoles (basin), populations, spin populations (M(A)) | `IMPLEMENTED-VERIFIED` | Closure gates; magnetization closure against a grid integral. |
| Molecular multipoles, ESP/field, EFG, NMR/EPR (g, A), polarizabilities | `NOT-IMPLEMENTED` | — |
| Gradients, Hessians, optimization, scans | `NOT-IMPLEMENTED` | Geometry from ORCA. |
| Excited states | `IMPLEMENTED-PARTIAL` | CI/CASSCF/DMRG roots with degenerate-manifold ensembles. No TDHF/TDDFT/EOM, no transition moments or oscillator strengths, no spectra, no root-following across geometries. |

### §10 Relativistic effect decomposition

| Item | Status | Evidence / notes |
|---|---|---|
| Comparison of molecular graphs | `IMPLEMENTED-PARTIAL` | `--compare-molecular-graphs` (CP creation/annihilation, Δρ). |
| Factorial / nonadditivity designs, NR/SR/SO/4c matrix, Z trends | `NOT-IMPLEMENTED` | — |

### §11 Real-space analysis

| Item | Status | Evidence / notes |
|---|---|---|
| ρ, ∇ρ, Hessian, ∇²ρ, G, K, V, H, ELF (4c, all components) | `IMPLEMENTED-VERIFIED` | Analysis self-test against PySCF to 1e-12. |
| Spin magnetization density, spin-polarized noncollinear ELF | `IMPLEMENTED-PARTIAL` | Implemented; closure checked. The spin ELF formula is not cross-checked against an external code. |
| ESP, electric field, transition/response/difference densities, current density | `NOT-IMPLEMENTED` | — |
| QTAIM CPs, bond paths, rings and cages, Poincaré–Hopf, structural stability warnings | `IMPLEMENTED-VERIFIED` | Validation suite criteria D (earlier revisions); topology preflight in every run. |
| Basins: IAS-first meshes, PROAIM rays, grid audit, independent reference integrators | `IMPLEMENTED-VERIFIED` | Closure gates (≤ 2e-6 e strict), mesh certificates (non-manifold, self-intersection, orientation), `tools/` references (SF₆ 11.65991 e). |
| LI/DI (determinant and 2-RDM), sum rule | `IMPLEMENTED-VERIFIED` | Closure identity checked per run. |
| Laplacian CPs (VSCC), plane maps, cubes | `IMPLEMENTED-VERIFIED` | Analysis self-test. |
| IQA | nonrelativistic `IMPLEMENTED`; relativistic `NOT-IMPLEMENTED` | `catrina-scf --iqa` (HF/KS/correlated RDMs, QTAIM or Becke atoms). Relativistic: the engine's `--qtaim-energy-partition iqa` **fails closed** in strict mode. Updated 2026-12-03. |
| LOL, NCI/RDG, IRI, IGM, Fukui, multicentre/aromaticity indices, source function, NG-QTAIM | `NOT-IMPLEMENTED` | — |
| ELF topology / basins | `NOT-IMPLEMENTED` | ELF is a field only. |

### §12–§13 Environment and dynamics

| Item | Status |
|---|---|
| Solvation, embedding, QM/MM, PBC, external fields, nuclear quantum effects | `NOT-IMPLEMENTED` |
| Real-time / nonadiabatic dynamics | `NOT-IMPLEMENTED` |

### §14–§15 Performance and workflow

| Item | Status | Evidence / notes |
|---|---|---|
| Multicore, adaptive resources, low priority, checkpoints/resume | `IMPLEMENTED-VERIFIED` | `hardware.py`, QTAIM resource policy, `--restart`, DHF checkpoint restart. |
| Batch queue of `.gbw` files | `IMPLEMENTED-PARTIAL` | Sequential GUI queue. No DAG, no parameter sweeps, no HPC adapters. |
| Scheduler adapters, containers | `NOT-IMPLEMENTED` | Installers only. |
| Cache keys from scientific parameters | `IMPLEMENTED-VERIFIED` | Hashed identities; incompatible caches are refused. |

### §16 Data model and formats

| Item | Status | Evidence / notes |
|---|---|---|
| Outputs | `IMPLEMENTED-PARTIAL` | JSON/CSV/NPZ/PNG/PDF/SVG; WFX (density-equivalent), Molden, cube, `.cplane.npz`, LaTeX/Markdown tables, `molecular_graph.json`, manifests with hashes. |
| Inputs | `IMPLEMENTED-PARTIAL` | ORCA `.gbw`/JSON; XYZ, MOL/SDF/PDB and SMILES via the builder for ORCA input generation. |
| FCHK, TREXIO, HDF5 result store, versioned schema with migrations | `NOT-IMPLEMENTED` | Schemas are named (`catrina-…-v1/v2`), but there are no migration tests. |

### §17 Trust and validation

| Item | Status | Evidence / notes |
|---|---|---|
| Separate certificate dimensions | `IMPLEMENTED-PARTIAL` | Many independent gates (integral QC, density contract, closure, topology, IAS geometry, RDM) are written separately, but they are reduced to one `FINAL SCIENTIFIC STATUS` and do not use the blueprint vocabulary. |
| Unit / regression tests in a test framework, CI tiers | `NOT-IMPLEMENTED` | Self-tests live inside the engine; the validation suite is manual; there is no pytest and no CI. |
| Cross-code benchmarks | `IMPLEMENTED-PARTIAL` | PySCF (fields, FCI, CISD), AIMAll criterion (needs `.sum` files), independent integrators. No DIRAC comparison. |
| Uncertainty model | `NOT-IMPLEMENTED` | Numerical closure is reported; basis, method and model uncertainties are not. |

### §18–§19 Visualization and UX

| Item | Status | Evidence / notes |
|---|---|---|
| 3D molecular graph, CP selection, basin and IAS paths, envelopes, isosurfaces, plane overlays | `IMPLEMENTED-PARTIAL` | QPainter renderer (works without OpenGL). No orbitals/spinors, no volume rendering, no GPU rendering. |
| Plane maps (contour, vector, gradient paths), zoom with recomputation, exports | `IMPLEMENTED-VERIFIED` | Analysis self-test (in-plane gradient check). |
| Tables window with units, LaTeX/CSV/Markdown export | `IMPLEMENTED-VERIFIED` | `catalog.selftest`. |
| State selector for correlated/excited/2c states | `IMPLEMENTED-PARTIAL` | New. Offscreen check only. |
| Plot Studio, linked selection across plots, animation, publication figure manifests, dashboards | `NOT-IMPLEMENTED` | — |

### §20–§22 AI assistant, API, citations

| Item | Status | Evidence / notes |
|---|---|---|
| AI scientific assistant | `NOT-IMPLEMENTED` | — |
| Stable Python API, plugins, notebooks | `NOT-IMPLEMENTED` | CLI only; the internal functions are private. |
| Citation management | `IMPLEMENTED-PARTIAL` | `HOW_TO_CITE.txt`, `citation.py`, manual bibliography (86 entries, hand-verified). No DOI-checking registry. |

## 6. Data model and compatibility risks

* **Canonical objects are implicit:** an argparse `Namespace` carries both configuration and run-time state (`args._qtaim_pair_density`, `args._post_hf_interaction_resolved`, …). `DensityRepresentation` (dataclass) and `PhysicalDensity4C` are the closest things to typed density objects.
* **Result folders are the public interface.** The GUI depends on file names (`atomic_properties.csv`, `qtaim_<state>/`, `x2c_<state>_correlation_summary.json`, `correlated_states_index.json`). Renaming any of them breaks the GUI and existing results.
* **Cache identities hash function source text.** Refactoring those functions (e.g. `reconstruct_x2c_density`) invalidates every user's DCB/X2C caches, which forces recomputation of the 4c SCF. Any refactor plan must keep or explicitly migrate these hashes.
* **ORCA coupling.** Geometry and basis come only from ORCA. ORCA version changes (`orca_2json` format, bohr factor) are handled by explicit conventions and audits.

## 7. Technical debt and risks

1. **Monolith.** `core.py` is 82 k lines, and `main_workflow` alone is 4 084 lines. Five functions exceed 1 400 lines, and testing pieces in isolation is hard. This is the main obstacle to the blueprint's modular architecture (§21) and to unit tests (§17).
2. **Configuration surface.** 1 169 options (622 `qtaim-*`, 179 `ias-*`), and 874 of them have no help text. Many are forensic or legacy switches.
3. **No test framework or CI.** Correctness rests on embedded self-tests, run-time gates and manual campaigns.
4. **Single input route (ORCA).** No in-house NR/SR SCF, which blocks §4.5/§10 designs without ORCA.
5. **Full in-core n⁴ spinor integrals for correlation.** These limit correlated methods to small molecules.
6. **Hardware assumptions untested:** no real-GPU test, and no systematic determinism test.
7. **Environment of this audit.** Only 2 cores and 7 GB here, with no ORCA and no AIMAll. Heavy-element validation and cross-code benchmarks cannot be reproduced in this environment.

## 8. What the audit implies for the next deliverables (inputs to B–F, not a plan)

* **Already strong, preserve:** the 4c DHF/X2C density chain; the QTAIM topology and basin certification; the RDM-based correlated and excited-state analysis; the 2c Hamiltonian comparison. These should be wrapped and tested, not rewritten.
* **Largest gaps against the blueprint:**
  * a test framework and CI (§17);
  * typed data objects and a documented Python API (§16, §21);
  * an in-house NR/SR reference path and the effect-decomposition laboratory (§4.5, §10);
  * the basis registry (§5);
  * properties and response (§9);
  * the missing real-space descriptors: IQA, NCI, LOL, ESP, Fukui (§11);
  * the Plot/Figure/Animation studio (§18);
  * workflows (§15).
* **Ordering constraint:** extracting modules from `core.py` must keep the source-hash cache identities stable, or ship a migration. Otherwise every user recomputes their 4c SCF.
