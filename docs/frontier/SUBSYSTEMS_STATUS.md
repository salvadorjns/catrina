# CATRINA — status of the 20 subsystems

This file is updated at every milestone. Reproducible evidence: `validation/bundles/` (`tools/benchmark_bundle.py`; input, output, oracle, error, source SHA-256, environment). `PASS_INTERNAL_QC` is the engine's internal quality control, not an external validation. A capability counts as implemented only when all four of these hold:

1. there is an executable computational path;
2. its equations are documented;
3. it has automated tests;
4. it has been compared with an independent reference.

The evidence column names the test or run that proves it.

| Status | Meaning |
|---|---|
| ✅ | Implemented and verified (test or recorded run against an independent reference). |
| 🟡 | Partial: the gap is stated. |
| ⬜ | Not implemented. |

## 1. Molecular model

| Item | Status | Evidence / gap |
|---|---|---|
| XYZ, MOL/SDF (V2000/V3000), PDB readers; SMILES (RDKit) | ✅ | `tests/unit/test_molecule.py` |
| Elements H–Og (Z = 1–118), charge, multiplicity validation | ✅ | same |
| Isotopes / mass numbers | ✅ | Nuclear model (`--nuclear-mass-numbers`); vibrational masses per atom (`catrina-scf --isotopes`, AME2020 masses), D2O = PySCF harmonic analysis with the same masses (`test_isotopic_frequencies`) |
| CIF reader, builder edits of isotopes/constraints, project file | ⬜ | — |

## 2. Basis Set Laboratory

| Item | Status | Evidence / gap |
|---|---|---|
| Offline Basis Set Exchange library, per-element choice, uncontraction | ✅ | `test_basis_registry.py` |
| Provenance with DOIs; ECP refusal | ✅ | same |
| Kinetic balance and linear-dependence audit (engine) | ✅ | engine gates |
| Basis generation, optimization, CBS extrapolation, visualization | ⬜ | — |

## 3. Integral Engine

| Item | Status | Evidence / gap |
|---|---|---|
| Gaussian 1e/2e, spinor, Gaunt, Breit (libcint) | ✅ | J/K equal to PySCF to 1e-15 |
| Pivoted Cholesky (a-priori bound τ), Coulomb-metric density fitting, spinor MO integrals from the vectors | ✅ | `test_scf_native.py`: residual ≤ τ for τ = 1e-4…1e-8; DF vectors = PySCF to 1e-13; spinor (ij\|kl) = exact to 1e-8 |
| **4c spinor Cholesky** (Dirac–Coulomb, LL+SS pair space) in the correlated stage (`--post-hf-eri cd`): removes the n2c⁴ AO tensors; the MO integrals are still assembled densely (nMO⁴) for the solvers, and Gaunt/Breit blocks stay exact | ✅ | `test_cholesky_4c.py`: MO integrals = exact no-pair to 3e-10 (τ=1e-9), 87 vectors / 1352 pairs |
| **HDF5 integral store** (chunked, checksummed, fingerprinted) with out-of-core J/K (scalar and 4c), MO vectors and MO blocks | ✅ | `test_integral_store.py` (J/K = exact to 1e-9; corruption detected; foreign molecule refused) |
| **Cholesky J/K in the own 4c DHF** (`DiracSCF(two_electron='cd')`) | ✅ | water E = exact to 8e-10 Eh |
| **Factorized CCSD energy** (no vvvv tensor) | ✅ | `test_ccsd_factorized.py`: = dense CCSD to 1e-10 Eh (4c water) |
| CD/DF in the hashed 4c DCB engine (`build_dhf`); factorized Λ/RDMs in the correlated stage | ⬜ | — |

## 4. Relativistic Hamiltonians

| Item | Status | Evidence / gap |
|---|---|---|
| 4c DC/DCG/DCB | ✅ | engine reference |
| X2C-1e, mmfX2C decoupling, picture change of the density | ✅ | engine reference |
| AMFI, X2CAMF, amfX2C, eamfX2C | ✅ | Ar spin–orbit and water vs 4c |
| Finite nucleus up to Z = 118 | ✅ | `test_superheavy_dirac.py`: Og¹¹⁷⁺ 1s vs radial Dirac, 1.4 ppm |
| NR reference SCF | ✅ | native set-up (RHF/UHF/ROHF) |
| sfX2C-1e and X2C-1e (spin–orbit) one-electron Hamiltonians in CATRINA's own SCF | ✅ | equal to PySCF to 3e-11 (water) and 3e-10 Eh (AuH, dyall-v2z, Gaussian nuclei) |
| **DKH1, DKH2 (scalar)** own implementation, in own SCF and `--scf-states` | ✅ | `test_hamiltonians.py`: odd/even order pattern vs exact Dirac (Z=20–80); water DKH2 = sfX2C to 2e-7 |
| **ZORA (spin-free and spin–orbit, van Wüllen model potential)** | ✅ | `test_zora_pauli.py`: Hg79+ 1s/2s/2p1/2/2p3/2 = radial ZORA solver to 1e-7 Eh |
| **Pauli (first-order MV + Darwin)** | ✅ | = analytic hydrogenic to 1.3e-4 rel. |
| **SNSO-scaled X2C-1e** | ✅ | Kr 4p SO splitting error vs 4c DHF 8 % → 2 % (slow test) |
| **DKH3, DKH4, DKH5 (scalar, arbitrary-order matrix DKH; `dkh.dkh_arbitrary`)** in own SCF, correlation, cards and GUI | ✅ | `test_dkh_orders.py`: orders 1–2 = closed forms to 1e-12; decontracted water spectrum → sfX2C to <1e-8 at DKH5; O7+ 1s = X2C at 4th order |
| Spin–orbit DKH, scaled ZORA, picture-change of ZORA/DKH properties | ⬜ | — |

## 5. SCF Engine

Common electronic-state model (`electronic_state.py`): every own SCF state → 4c layout (picture change for X2C), HDF5 record, compatibility registry; analysed in the main run with `--scf-states` (✅ `test_electronic_state.py`, slow `test_native.py`).

| Item | Status | Evidence / gap |
|---|---|---|
| DHF (Kramers-restricted/unrestricted), open-shell ladder, stability | ✅ | engine reference |
| RHF/UHF/ROHF (reference for the native 4c set-up) | ✅ | PySCF in process |
| **CATRINA's own SCF**: RHF, UHF, GHF; RKS, UKS, GKS (LDA/GGA/meta-GGA/hybrids/range-separated); NR, sfX2C-1e, X2C-1e; exact/CD/DF integrals (`catrina-scf`) | ✅ | `test_scf_native.py`: all equal to PySCF to ≤3e-11 Eh |
| **Four-component DHF and DKS (Dirac–Coulomb)** | ✅ | equal to PySCF DHF/DKS to 1e-11 Eh (`test_scf_native.py`) |
| **Gaunt/Breit in own DHF/DKS** | ✅ | `test_hamiltonians.py`: DHF = PySCF to 4e-11; DKS/B3LYP Gaunt and Breit = PySCF DKS to 1e-8 |
| ROHF/ROKS own, noncollinear functionals | ⬜ | — |

## 6. Correlation Engine

| Item | Status | Evidence / gap |
|---|---|---|
| **CCSD (CATRINA's own)**: amplitudes, Λ, unrelaxed 1/2-RDM, complex spinors | ✅ | `test_ccsd.py`: equal to PySCF to 1e-9 in E and 1e-7 in the RDMs; = FCI for 2 electrons; self-test |
| **(T) (CATRINA's own)** for complex spinors | ✅ | `test_ccsd.py`, self-test: equal to PySCF to 1e-13; cross-checked in every `gccsd_t` run |
| **EOM-EE-CCSD (CATRINA's own)**: excitation energies from the CC Jacobian (JAX), non-Hermitian Davidson | ✅ | `test_ccsd.py`, self-test: equal to PySCF EOMEE to 2e-10 |
| MP2, CISD; CCSD(T) response densities | ✅ | PySCF solvers |
| CIS, CISD-CI, CASCI, MRCISD(+Q), FCI (CATRINA GAS-CI) | ✅ | self-test against PySCF FCI |
| CASSCF 4c (CATRINA) | ✅ | gradient vs finite differences |
| DMRG (block2) | ✅ | vs GAS-CI |
| **Orbital-relaxed MP2/CCSD dipoles** (own GHF + spinor CCSD, any own 2c Hamiltonian; field inside h before decoupling) | ✅ | `test_correlated_properties.py`: GCCSD energy = PySCF RCCSD to 1e-8; relaxed μ_z = PySCF RCCSD finite field to 1e-6 a.u.; unrelaxed (Λ) differs by 2e-3 |
| **EOM-CCSD left vectors, transition moments, oscillator strengths, transition 1-RDMs** (`engine/eom_properties.py`; GHF with any own 2c Hamiltonian) | ✅ | `test_eom_properties.py`: H₂ 6-31G** f = FCI to 1e-8; biorthonormality < 1e-10 |
| **Analytic Z-vector relaxed CCSD first-order properties** (`relaxed_ccsd_gradient_analytic`, any one-electron operator) | ✅ | `test_correlated_properties.py`: water dipole = Richardson-extrapolated PySCF RCCSD finite field to 2e-9 a.u. |
| **CASSCF/RASSCF/GASSCF for every own 2c Hamiltonian** (`mcscf2c.GASSCF`) | ✅ | `test_mcscf2c.py`: CASSCF = PySCF to 5e-13 Eh; RAS-CI = projected FCI to 1e-14; inter-subspace orbital gradient = finite differences |
| **SC-NEVPT2** (determinant space, Kramers-pair labels; `nevpt2.py`) | ✅ | = PySCF `mrpt.NEVPT` to 2e-9 Eh (water CAS(4,4)); 1e-7 from own CASSCF (LiH) |
| **Heat-bath selected CI + EN-PT2** (`selected_ci.py`) | ✅ | `test_selected_ci.py`: → FCI to 1e-9 Eh |
| **IP/EA-EOM-CCSD = Fock-space CCSD (0,1)/(1,0)** (`eom_ip_ea`) | ✅ | `test_eom_ip_ea.py`: = PySCF EOM-IP/EA to 1e-7 Eh |
| **General-order CC (CCSDT, CCSDTQ, …)** determinant-based (`engine/cc_general.py`; small systems) | ✅ | `test_cc_general.py`: CCSD = PySCF 1e-10; CCSDT (3 e⁻) = FCI 1e-12; complete level = FCI |
| KR-CI | ✅ | spinor GAS-CI is the same wave function (no time-reversal speed-up) |
| **IC-CASPT2** (spinor, determinant space, IPEA 0; `caspt2.py`) | ✅ | `test_caspt2.py`, bundle `caspt2_water`: = PySCF 2.15 `mrpt.caspt2` to 4e-9 Eh |
| **MP2.5, MP3, MP4(DQ/SDQ/SDTQ), CISD+Q, LCCD, LCCSD/CEPA(0), CEPA(1), CEPA(3), ACPF, AQCC, CCD** for every reference (`manybody.py`; rhf/uhf with scalar Hamiltonians, ghf X2C/ZORA-SO, dhf no-pair) | ✅ | `test_manybody.py`: MP2/MP3/MP4 (S, D, T, Q) = full-space Rayleigh–Schrödinger PT to 1e-10 Eh; CISD, CCD = PySCF; CEPA(1)/(3), ACPF, AQCC = FCI for 2 e⁻; CLI routes rhf/DKH3, ghf/X2C, dhf |
| **SCS/SOS-MP2, CCSDT, CCSDT(Q), CCSDTQ, BCCD, BCCD(T)** (PySCF solvers on CATRINA's reference; rhf/uhf) | ✅ | spin components sum to MP2; CCSDTQ = FCI (LiH, water STO-3G) |
| **Double hybrids** (B2PLYP, B2GP-PLYP, mPW2PLYP, PBE0-DH, PBE-QIDH; rks/uks) | ✅ | `test_manybody.py`: = PySCF (same functional + MP2 on the KS object) to 3e-5 Eh (grid) |
| **Static/dynamic correlation indices** (I_ND, I_D, I_T, N_U, M; T1, D1, D2, c0²) for every correlated result (`correlation_diagnostics.py`) | ✅ | `test_benchmark.py`: limits (closed shell 0; H₂ at dissociation I_ND = 0.5, M = 1) |
| **CASSCF multi-start** (SCF orbitals and MP2/UHF natural orbitals, lowest kept; singlets with the spin-symmetric solver) | ✅ | water STO-3G CAS(4,4): finds −75.0086 where the SCF start stops at −74.985 |
| **Benchmark matrices** (`catrina-benchmark`: Hamiltonians × methods × basis contracted/decontracted, curves, R_e/D_e/ω_e, static/dynamic decomposition; local, LSF, Slurm, PBS) | ✅ | `test_benchmark.py` (dry-run matrix, LiH curve, LSF scripts); verification matrix LiH all methods × 14 Hamiltonians × 2 contractions |
| **NEVPT2/CASPT2 on 2c and 4c CASSCF spinors** (`--correlation` on ghf/dhf; multi-start 2c CASSCF) | ✅ | 2c NR = scalar CASSCF/NEVPT2/CASPT2 to 2e-10 Eh (water); DC vs X2C correlation energies agree to 2e-6 Eh |
| CASPT2 with IPEA shift; FS-CC (1,1) sector; tensor (amplitude-based) CCSDT for large spinor systems; DLPNO approximations; dispersion corrections of double hybrids | ⬜ | — |

## 7. RDM Engine

| Item | Status | Evidence / gap |
|---|---|---|
| 1/2-RDM conventions, traces, partial trace, energy from RDMs, natural spinors | ✅ | correlated self-tests |
| Relaxed first-order properties of MP2/CCSD (exact derivative by finite field) | ✅ | see subsystem 6 |
| EOM transition 1-RDMs | ✅ | see subsystem 6 |
| Analytic Z-vector (orbital-relaxed) CCSD properties | ✅ | see subsystem 6 |

## 8. Properties Engine

| Item | Status | Evidence / gap |
|---|---|---|
| QTAIM atomic properties, multipoles, magnetization | ✅ | engine reference |
| Molecular electrostatic potential | ✅ | see subsystem 12 |
| Dipole moment (all states, incl. 4c small component) | ✅ | = PySCF RHF/DHF |
| Gradients (finite differences, every method/Hamiltonian), BFGS optimization, harmonic frequencies, IR intensities (`catrina-scf --optimize --frequencies`) | ✅ | `test_hamiltonians.py`: gradient = PySCF analytic to 1e-7; frequencies = PySCF analytic Hessian within 0.5 cm⁻¹; IR within 0.2 % of PySCF-dipole route |
| Analytic gradients, transition states, reaction paths | ⬜ | — |
| **External field and point charges in every Hamiltonian** (`catrina.perturbations`, inserted in V and W before X2C/DKH/ZORA decoupling, also 4c) | ✅ | `test_properties.py`: finite-field dipole = analytic dipole for RHF, GHF/X2C-1e and 4c DHF |
| **Static polarizability**: analytic (RHF/RKS linear response) and finite field (every state; `catrina-scf --polarizability`) | ✅ | response = PySCF to 4e-11; finite field = response to 1e-5 |
| **Electric field gradient** at nuclei (NR, X2C picture-changed and 4c densities; `--efg`) | ✅ | NR = `pyscf.prop.efg` to 2e-7; 4c = PySCF DHF EFG integrals on CATRINA's density to 1e-6 |
| **NMR shielding** (GIAO and common origin; RHF and RKS LDA/GGA/hybrids, nonrelativistic; `--nmr`) | ✅ | `test_nmr.py`: water O 347.6487 ppm = pyscf-properties oracle to 5e-6; GIAO xc term = PySCF; RKS translation invariance |
| **QM/MM electrostatic embedding** (point charges, every Hamiltonian; `--point-charges`) | ✅ | = `pyscf.qmmm` to 1e-9 Eh |
| **EPR g tensor, four-component Kramers doublets** (`catrina-scf --method dhf --gtensor`) | ✅ | `test_epr.py`: hydrogen-like 1s (Z=1/50/80) = Dirac/Breit to 5e-7, 2p1/2 to 1e-5; Li ²S shift −1.4e-5 vs exp. −1.8e-5 |
| **Hyperfine A tensor, four-component Kramers doublets** (`--hyperfine ATOMS --g-nuclear`) | ✅ | `test_hyperfine.py`: H-like 1s (H, Ca¹⁹⁺, Sn⁴⁹⁺) = Breit/Dirac to 1e-4/2e-3/1e-2; ⁷Li axis component 381 MHz (exp. 401.75). Transverse components of Kramers-unrestricted many-electron determinants lack core polarization (documented, axis component reported) |
| **Induced current density** (GIAO, GIMIC-type; RHF/RKS/UHF/UKS; planes by atoms/points/vectors, cubes, ring currents, animations; `--current-density`) | ✅ | `test_currents.py`: translation invariance (RHF, UHF/UKS cation); UHF = RHF for CO; no flux through the molecular plane; benzene ring current +12.95 nA/T |
| **Scalar-relativistic current density** (London derivative of Δh by RI; sfX2C-1e/DKH/ZORA; `--current-relativistic`) | ✅ | `test_currents.py` (slow): HBr residual gauge error < 0.5 %; AuH relativistic change 6.7 % vs gauge error 0.26 % |
| **catrina-field** (integrate, flux, stats, arithmetic on planes and cubes; VTK/cube/CSV) | ✅ | `test_currents.py`: |J| recomputed from components to 1e-12; cube round trip |
| **NICS** at points (ring centres, bond midpoints, any point) and NICS_iso/NICS_zz maps on planes (`--nics`, `--nics-plane`) | ✅ | `test_wfn_fields.py`: NICS at a nucleus = −σ(nucleus) to 1e-6 ppm; benzene NICS(1)_zz −29.0 ppm (RHF/6-31G) |
| **Magnetizability** (GIAO, rhf/rks, PySCF prop) | ✅ | `test_wfn_fields.py`: water −2.87 au (RHF/6-31G); benzene −1.047e-27 J/T² vs ≈ −0.91e-27 exp. |
| **NMR spin–spin couplings** J (FC+SD+PSO+DSO, rhf/uhf, PySCF prop; `--ssc`) | ✅ | `test_wfn_fields.py`: water ¹J(¹⁷O,¹H) −85 to −102 Hz (RHF), symmetric pairs equal |
| **Nonrelativistic hyperfine** (uhf/uks, PySCF prop) | ✅ | `test_wfn_fields.py`: OH radical, A_iso(H) < 0 |
| **Wave-function files**: properties on planes/cubes/points from WFX/WFN/Molden/fchk/gbw (`catrina-field plane|cube|points`), stored fchk correlated densities, `--basis file`, `--no-scf`, WFX/WFN export (`--wfx`); VTI/VTS/DX/XSF writers | ✅ | `test_wfn_fields.py`: WFX round trip 1e-15, WFN 1e-9 (RHF, UHF); ∇ρ, ∇²ρ vs finite differences; local virial theorem; ESP vs PySCF 1e-10; VTK 9 re-reading |
| Spin–orbit / four-component current density; reading Gaussian's perturbed densities | ⬜ | — |
| Noncollinear (three-axis) hyperfine; finite-nucleus magnetization (Bohr–Weisskopf); relativistic (2c/4c) NMR shielding and spin–spin couplings; nonrelativistic g tensor (PySCF module fails); finite-field SCF with London orbitals | ⬜ | — |

## 9. Response & Spectroscopy

| Item | Status | Evidence / gap |
|---|---|---|
| Excited states from CI/CASSCF/DMRG | ✅ | H₂, OH, water |
| EOM-CCSD excitation energies | ✅ | see subsystem 6 |
| **TDHF/TDDFT (RPA, TDA/CIS), singlets/triplets, oscillator strengths, UV-Vis spectra** (`catrina-scf --excited`) | ✅ | `test_tddft.py`: = PySCF tdscf to 1e-8 Eh / 1e-7 in f (HF, B3LYP, CAM-B3LYP) |
| IR spectra (harmonic) | ✅ | see subsystem 8 |
| **Raman activities** (Placzek, from finite-difference polarizability derivatives along normal modes; `--raman`) | ✅ | water HF/6-31G 12.92 / 92.94 / 49.93 Å⁴/amu = PySCF-polarizability route |
| **EOM-CCSD intensities** | ✅ | see subsystem 6 |
| **Matrix-free TDHF/TDDFT for UHF/UKS (spin-conserving), GHF and X2C references** (`response.py`, `--excited`) | ✅ | `test_response.py`: = PySCF tdscf (RHF/UHF/RKS/UKS, TDA and RPA); GHF = dense PySCF A/B; X2C TDA = dense own A; picture-changed transition dipoles |
| Four-component (Dirac) linear response; GKS non-collinear kernel; range-separated hybrids in the matrix-free kernel; analytic excited-state gradients | ⬜ | — |

## 10. Relativity Laboratory

| Item | Status | Evidence / gap |
|---|---|---|
| 2c Hamiltonians vs 4c comparison | 🟡 | No factorial designs or NR/SR/SO ladder yet. |

## 11. QTAIM / IQA

| Item | Status | Evidence / gap |
|---|---|---|
| Densities, gradients, Hessians, CPs, classification, gradient paths, IAS, basin integration, zero flux, charges, LI/DI | ✅ | engine reference, self-tests; bundle `auh_dc_dyallv2z_native` (4c Dirac–Coulomb, dyall-v2z, native set-up): E(DHF) = −19036.118108011 Eh, q(Au) = +0.0525, DI(Au,H) = 1.155, sum rules to 1e-6 e (E1 only; no external 4c QTAIM reference). The run resumed from the engine's validated SCF cache after interrupted attempts (logged as a cache hit in `run/run.out`). |
| IQA (nonrelativistic): HF, UHF, KS (LDA/GGA/meta-GGA/global hybrids, amalgamated xc), FCI/CASSCF/CCSD/MP2 RDMs; QTAIM or Becke atoms | 🟡 | `catrina/iqa.py`, `test_iqa.py`, bundle `iqa_nonrelativistic`: closure < 2e-5 Eh, Coulomb/exchange sums = analytic J/K, one-electron and dissociation limits (E1/E2). No external IQA table compared yet (no E3). |
| IQA (relativistic) | ⬜ | Fails closed. ADF/AMS 2026.1 offers scalar-ZORA IQA with interatomic terms only and no spin–orbit (gauge dependence); no general 2c/4c formulation found (register B). |
| Relativistic basin definitions (SR-ZORA, modified Dirac equation) | ⬜ | CATRINA's basins are zero-flux surfaces of the 4c density ρ_D; MDE basins (Zapata-Escobar & Maldonado 2025–2026) are not implemented and must be compared before claiming a unique relativistic atom. |

## 12. Density Analysis

| Item | Status | Evidence / gap |
|---|---|---|
| ELF (incl. spin-polarized noncollinear) | ✅ | analysis self-test |
| LOL, NCI (RDG, sign(λ₂)ρ), IRI, IGMH, MEP (incl. 4c density, finite nuclei), Fukui (f⁺, f⁻, f⁰, dual; condensed Hirshfeld) | ✅ | `test_density_descriptors.py`, analysis self-test: Hessian vs finite differences, MEP vs PySCF rinv (1e-12) and 4c spinor integrals (1e-10), Hirshfeld gradients vs finite differences, ∫f± = 1 |
| **ELF topology**: attractors, core/mono-/disynaptic basins, populations (all states incl. 4c) | ✅ | `test_elf_topology.py`: water B3LYP C 2.17, V(O) 2.26×2, V(O,H) 1.66×2 vs literature |
| **IAO/IBO** (real and complex spinors, incl. X2C spin–orbit; `orbital_analysis.py`) | ✅ | `test_orbital_analysis.py`: IAO = PySCF to 1e-10, IBO functional = PySCF IBO to 1e-8; GHF = closed shell |
| **LI/DI, I_ring, MCI, PDI, FLU, HOMA** from AOMs (QTAIM or fuzzy Becke/Hirshfeld), spinor densities (`chemical_indices.py`) | ✅ | `test_chemical_indices.py`: textbook formula to 1e-12, brute-force MCI, LI+DI/2 = N, GHF = RHF |
| **Source function** (fuzzy atoms) | ✅ | Σ_A SF_A = ρ to 1e-5 rel. |
| **Stress tensor, NG-QTAIM BCP descriptors** (eigenvalues/vectors, stiffness, ellipticity) | ✅ | Tr σ = V to 1e-10 |
| NBO/NAO, NG-QTAIM bond-path framework sets, promolecular IGM | ⬜ | — |

## 13. External Environment

| Item | Status |
|---|---|
| **PCM: C-PCM, COSMO, IEF-PCM, SS(V)PE** (SWIG; every own SCF method/Hamiltonian; `--pcm`) | ✅ = `pyscf.solvent.pcm` to 1e-13 Eh (`test_solvation.py`) |
| **QM/MM electrostatic embedding** | ✅ = `pyscf.qmmm` (subsystem 8) |
| **Frozen-density embedding** (LDA/GGA nonadditive xc, Thomas–Fermi or PW91k kinetic; freeze-and-thaw; `--fde`, `--freeze-thaw`) | ✅ potential = exact derivative (LDA and GGA); electrostatics = supermolecule; water dimer FaT −5.05 vs CP-supermolecular −4.89 kcal/mol (`test_embedding.py`). No charge transfer; no covalent cuts; no 2c/4c subsystems |
| Freeze-and-thaw, GGA nonadditive kinetic functionals, PBC | ⬜ (PBC evaluated: not in v1.0) |

## 14. Nuclear & QED

| Item | Status | Evidence / gap |
|---|---|---|
| Finite Gaussian nucleus Z ≤ 118 | ✅ | see subsystem 4 |
| **Fermi nucleus and Uehling potential** (erf fit + quadrature correction; own SCF, all Hamiltonians; `--nucleus fermi --uehling`) | ✅ | Uehling 1s shift vs Yerokhin–Shabaev tables (Z=50, 80, 92) to 1e-4 rel.; U91+ Fermi+Uehling in basis = radial Dirac to 7e-8 Eh (slow tests) |
| **Recoil: normal and specific mass shifts** (any RDMs; `recoil.py`) | ✅ | H = reduced-mass shift; He FCI ⟨p₁·p₂⟩ 0.1594 vs exact 0.15907 (`test_recoil.py`) |
| **Molecular recoil: diagonal Born–Oppenheimer correction** (`recoil.dboc_determinant`, wave-function overlaps) | ✅ | `test_recoil.py`: He = NMS+SMS to 1e-8; H = T/M; H₂ HF ≈ 101 cm⁻¹ |
| **QED hydrogenic unit test** | ✅ | `test_qed.py`: Z=80 Uehling, WK, FG self-energy vs Yerokhin–Shabaev; Cs 5s FG vs Ginges–Berengut |
| Fermi/Uehling in the 4c DCB engine; relativistic (Shabaev) recoil; self-energy potential (Flambaum–Ginges needs the magnetic form-factor operator in the 4c basis) | ⬜ | — |

## 15. Nuclear Quantum Effects

| Item | Status |
|---|---|
| NEO, tunnelling | ⬜ (evaluated: no open reference implementation in this environment; not in v1.0) |

## 16. Dynamics

| Item | Status |
|---|---|
| **BOMD** (velocity Verlet, any state; Bussi canonical thermostat (default) and Berendsen (equilibration only, not canonical); `dynamics.py`) | ✅ = PySCF NVE to 1e-7 bohr; Bussi reproduces the canonical ⟨K⟩, var(K), ⟨V⟩ of a harmonic model to 3/10/5 % (`test_dynamics.py`) |
| Ehrenfest, nonadiabatic, real-time | ⬜ |

## 17. HPC & Workflow

| Item | Status | Evidence / gap |
|---|---|---|
| Multicore, adaptive resources, checkpoints, caches, optional CuPy | ✅ | engine reference |
| **Campaign DAG** (`catrina-campaign`: dependencies, threads or task-level MPI ranks via mpi4py, content-addressed cache, failure propagation, manifest) | ✅ | `test_campaign.py` (order, cycles, cache, skipped dependents, real catrina-scf job) |
| **Slurm/PBS export** (`--scheduler slurm|pbs`, `--submit`, `--collect`: one script per job, afterok dependencies, exit codes into the manifest) | ✅ | `test_campaign.py`: directives, dependency chain, execution through a fake scheduler, collect, cache on resubmission. Not tested on a real cluster |
| Distributed-memory (MPI) parallelism inside one calculation | ⬜ | — |
| **Offline installation** (`tools/build_wheelhouse.py`, `--offline` in both installers, SHA-256 verification) | ✅ | `test_offline_install.py` (no-index install into a fresh environment; corrupted wheel detected) |
| **core.py split, first extraction** (option defaults, command-line parser) | 🟡 | defaults, all 1094 parsed options and SCF cache signatures identical before/after. Partial: `engine/core.py` still has 79 450 lines; the engine is not yet modular. |
| Further core.py modularization (SCF, topology, basins, properties as separate modules with equivalence tests) | ⬜ | must keep the source-hash cache identities stable |

## 18. Validation Engine

| Item | Status | Evidence / gap |
|---|---|---|
| <!-- sync:tests -->Engine self-test (59/59 contracts); pytest suite (858 tests + 28 slow, 130 files)<!-- /sync:tests --> | ✅ | `tests/` |
| Certificates per dimension, uncertainty model, CI | 🟡 | — |

## 19. Visualization Studio

| Item | Status | Evidence / gap |
|---|---|---|
| 3D molecular graph, CPs, basins, isosurfaces, plane maps (QPainter) | ✅ | — |
| **VTK viewer** (`catrina-view`, Tools ▸ VTK viewer: isosurfaces ±, volume rendering, cut planes, molecule, CPs, normal-mode animation, PNG/GIF; QPainter fallback without VTK) | ✅ | `test_viewer_vtk.py`: isosurface of exp(−r²) = analytic sphere volume/area within 1 % (also on a sheared, non-orthogonal grid); off-screen PNG and GIF |

## 20. Plot & Publication Studio

| Item | Status | Evidence / gap |
|---|---|---|
| Matplotlib maps, tables with LaTeX export | ✅ | — |
| **Plot Studio** (`catrina-plot`, Tools ▸ Plot Studio: UV-Vis/IR/Raman with Gaussian/Lorentzian broadening, SCF convergence, MD energies; journal/slide presets; multi-panel and overlay figures; provenance metadata in the file and a sidecar JSON; PNG/SVG/PDF) | ✅ | `test_plot_studio.py` (broadening area, all figure kinds, panels/overlay, metadata hashes, GUI windows offscreen) |
| Multipanel figures, automatic reports | ⬜ | — |
