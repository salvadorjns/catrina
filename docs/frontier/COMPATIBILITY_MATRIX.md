# CATRINA 1.0 — compatibility matrix

Which combinations are implemented. A combination that is not listed is **not available**, even when each
of its parts exists separately. "Validated" names the test or bundle; "runs" means the code path is
exercised but has no independent reference yet (evidence level E0/E1 in `EVIDENCE_LEVELS.md`).

The machine-readable part of this table for SCF states and analyses is
`catrina.electronic_state.COMPATIBILITY`; the GUI and the engine refuse combinations that are not there.

## 1. SCF states (`catrina-scf`, engine `--scf-states`)

| Method | NR | sfX2C-1e | X2C-1e / X2C-SNSO (SOC) | DKH1/DKH2 | ZORA (scalar) | ZORA-SO | 4c DC | 4c DC+Gaunt/Breit |
|---|---|---|---|---|---|---|---|---|
| RHF / RKS | ✅ | ✅ | — (needs GHF/GKS) | ✅ | ✅ | — | — | — |
| UHF / UKS | ✅ | ✅ | — (needs GHF/GKS) | ✅ | ✅ | — | — | — |
| GHF / GKS | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — | — |
| DHF / DKS | — | — | — | — | — | — | ✅ | ✅ (DHF and DKS) |

Functionals: LDA, GGA, meta-GGA, global and range-separated hybrids through Libxc (RKS/UKS/GKS);
DKS: LDA/GGA/global hybrids with the collinear functional of the four-component density; no range-separated
functionals.

## 2. Integral modes

| Stage | Exact | Cholesky (CD) | Density fitting (DF) |
|---|---|---|---|
| Own NR/2c SCF (`catrina-scf --eri`) | ✅ | ✅ | ✅ |
| Own 4c DHF (`DiracSCF(two_electron='cd')`) | ✅ | ✅ (Coulomb) | — |
| Hashed 4c DCB engine (`build_dhf`) | ✅ | — | — |
| 4c correlated stage (`--post-hf-eri`) | ✅ | ✅ (Dirac–Coulomb; Gaunt/Breit blocks exact) | — |
| 2c CASSCF/GASSCF/NEVPT2/CASPT2 (`mcscf2c`) | — | ✅ (always) | — |
| Factorized Λ / RDMs of correlated methods | — | — (MO integrals assembled densely) | — |

## 3. Open shells, spin–orbit coupling, external fields, nuclear models

| State | Open shell | SOC | Electric field / point charges | Fermi nucleus | Uehling VP |
|---|---|---|---|---|---|
| RHF/RKS | — | — | ✅ | ✅ | ✅ |
| UHF/UKS | ✅ (collinear) | — | ✅ | ✅ | ✅ |
| GHF/GKS + X2C/ZORA-SO | ✅ | ✅ | ✅ | ✅ | ✅ |
| DHF/DKS | ✅ (Kramers-unrestricted) | ✅ (all orders) | ✅ | ✅ | ✅ |
| Hashed 4c DCB engine | ✅ | ✅ | — | — (Gaussian nucleus) | — |

## 4. Environment

| Model | NR / 2c own SCF | 4c DHF/DKS | Correlated methods |
|---|---|---|---|
| PCM (C-PCM, COSMO, IEF-PCM, SS(V)PE), equilibrium | ✅ validated (= `pyscf.solvent.pcm`) | — | — |
| Non-equilibrium PCM (excitations) | — | — | — |
| QM/MM point charges | ✅ | ✅ | through the orbitals only |
| FDE (LDA/GGA nonadditive, freeze-and-thaw) | ✅ RHF/UHF/RKS/UKS, NR or scalar | — | — |
| FDE + PCM in one run | — | — | — |

## 5. Correlated and multiconfigurational methods

| Method | Hamiltonians | Open shell | Densities for QTAIM | Validated |
|---|---|---|---|---|
| MP2, CISD | 4c DC(+G/B), 2c | ✅ (spinor) | ✅ | PySCF solvers on CATRINA integrals |
| CCSD, Λ, RDMs, (T) | 4c, 2c | ✅ | ✅ (unrelaxed Λ; relaxed dipole via Z-vector) | `test_ccsd.py` |
| EOM-EE/IP/EA-CCSD, transition moments | 4c, 2c | ✅ | transition densities | `test_eom_*` |
| CIS, CI, CASCI, MRCISD, FCI, GAS-CI | 4c, 2c | ✅ | ✅ | `test_mcscf2c.py`, `test_selected_ci.py` |
| CASSCF / RASSCF / GASSCF | 4c, 2c (NR, X2C, DKH, ZORA) | ✅ | ✅ | `test_mcscf2c.py` |
| SC-NEVPT2 | 2c | ✅ | energy only | `test_mcscf2c.py` |
| IC-CASPT2 (IPEA 0) | 2c | ✅ | energy only | `test_caspt2.py` |
| HCI + EN-PT2 | 4c (engine); 2c spinor integrals through the Python API | ✅ | variational part | `test_selected_ci.py` |
| CCSDT, CCSDTQ (determinant based) | 4c (engine); 2c spinor integrals through the Python API | ✅ | — | small systems only |
| DMRG (block2, optional GPL) | 4c (engine); 2c spinor integrals through the Python API | ✅ | ✅ | external solver |
| MP2.5, MP3, MP4(DQ/SDQ/SDTQ), CISD+Q, LCCD, LCCSD, CEPA(1), CEPA(3), ACPF, AQCC, CCD (`--correlation`, `manybody.py`) | NR, sfX2C, DKH1–5, ZORA (rhf/uhf); X2C-1e, SNSO, ZORA-SO (ghf); 4c DC/DCG/DCB (dhf) | ✅ | natural occupations (amplitude density) | `test_manybody.py`, verification matrix |
| SCS/SOS-MP2, CCSDT, CCSDT(Q), CCSDTQ, BCCD(T) (`--correlation`) | scalar (rhf; uhf: SCS/SOS-MP2, CCSDT, BCCD) | ✅ (uhf as listed) | — | `test_manybody.py`, verification matrix |
| CASSCF, NEVPT2, CASPT2 via `--correlation` on ghf/dhf | 2c (GASSCF spinors), 4c no-pair (4c CASSCF spinors) | ✅ | energy only | `test_manybody.py` (2c NR = scalar to 1e-7), verification matrix |
| Double hybrids (B2PLYP, B2GP-PLYP, mPW2PLYP, PBE0-DH, PBE-QIDH) | NR and scalar (rks/uks) | ✅ | — | `test_manybody.py` |
| 4c CASSCF-based CASPT2, FS-CC (1,1), tensor CCSDT | — | — | — | not implemented |

## 6. Properties

| Property | States | Notes / validation |
|---|---|---|
| Dipole (expectation value) | all SCF states; correlated densities | picture-changed operator for 2c states (`test_picture_change.py`) |
| Polarizability, analytic | RHF/RKS, NR | = PySCF response |
| Polarizability, finite field | all states incl. 4c | |
| EFG | all states | = `pyscf.prop.efg` (NR) |
| IR frequencies, geometry optimization | all states (finite-difference gradients) | no analytic gradients |
| Raman | RHF/RKS, NR | |
| NMR shielding (GIAO) | RHF/RKS, NR (LDA/GGA/hybrids) | no 2c/4c NMR |
| EPR g tensor | DHF/DKS Kramers doublets | exact Dirac H-like (`test_epr.py`) |
| Hyperfine A tensor | DHF/DKS Kramers doublets | exact Dirac H-like (`test_hyperfine.py`); transverse components of Kramers-unrestricted many-electron states lack core polarization |
| TDHF/TDDFT (dense) | RHF/RKS, NR (singlets, triplets; RPA/TDA; range-separated) | = PySCF tdscf |
| TDHF/TDDFT (matrix-free) | UHF/UKS (spin-conserving), GHF, 2c SCF states with non-RS functionals | = PySCF (UHF/UKS), dense (GHF, X2C); other 2c Hamiltonians run |
| 4c response, GKS kernel, excited-state gradients | — | not implemented |
| Recoil (normal + specific mass shift) | NR/2c, correlated two-body densities | no relativistic (Shabaev) recoil |
| Pauli first-order relativistic corrections | RHF/RKS, NR | perturbative, not a variational state |

## 7. Density analysis (all SCF states of section 1 and the correlated densities of section 5)

QTAIM topology and basins, ELF/LOL, NCI/RDG, IRI, IGMH, ESP, Fukui functions, source function, stress
tensor descriptors, delocalization and aromaticity indices; IAO/IBO for RHF/RKS and GHF/GKS states.
IQA: nonrelativistic only (RHF/UHF/RKS/UKS without range separation; FCI, CASSCF, CCSD, MP2 RDMs on RHF
orbitals; QTAIM or Becke atoms; isolated molecule: no fields, point charges, PCM, FDE or QED potentials).
Not implemented: relativistic IQA (any 2c/4c Hamiltonian, ZORA included), MDE relativistic basins, NBO/NAO, NG-QTAIM trajectories (bond-path framework sets), tracking of
critical points along scans. See the interpretation chapter of the manual for what each descriptor means.

## 8. Dynamics and workflows

| Feature | Scope |
|---|---|
| BOMD (velocity Verlet) | any SCF state (finite-difference forces) |
| Thermostats | Bussi (canonical, default); Berendsen (equilibration, not canonical) |
| Ehrenfest / non-adiabatic dynamics | — |
| Campaigns | threads; task-level MPI (mpi4py); Slurm/PBS scripts with dependencies |
| MPI inside one calculation | — |
| Periodic systems (PBC), NEO | — |

## Maturity catalog

* **Mature** (independent references, routinely tested): own NR/2c SCF; 4c DHF/DKS with Gaunt/Breit;
  Fermi nucleus and Uehling; CCSD/Λ/EOM; CASSCF/NEVPT2; QTAIM pipeline; ELF basins; PCM; TDHF/TDDFT
  (closed shell); g tensor.
* **Experimental** (validated on small cases, limited scope): IC-CASPT2; matrix-free open-shell and 2c
  response; hyperfine A tensor; picture-changed DKH/ZORA densities; nonrelativistic IQA; FDE GGA/freeze-and-thaw; HCI;
  determinant CCSDT/Q; Bussi thermostat; Slurm/PBS export (not tested on a real cluster); recoil.
* **Future** (not implemented): 4c response and NMR; analytic gradients; relativistic IQA; NBO;
  NG-QTAIM trajectories; CD/DF through Λ/RDMs; FS-CC (1,1); 4c PCM and non-equilibrium PCM;
  self-energy QED and Shabaev recoil; PBC/NEO; distributed-memory MPI.
