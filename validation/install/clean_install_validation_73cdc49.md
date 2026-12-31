# CATRINA clean-install validation (build 73cdc49)

Two clean installs on a virtual machine with 2 cores and 8 GB, each from the desktop installer into an empty home.

**Full validation, build f66b616.** Installer `CATRINA_v1.0_desktop.sh` (build f66b616) into HOME=/home/claude/work/cleanhome11; then `catrina-validate` (114 atlas test files of the installed copy, 38 min), `catrina-engine --self-test` and `catrina-atlas --verify`.

- atlas verification: 262 entries, 0 problems
- self-test: QTAIM STARTUP CONTRACT SUITE (FULL_FORENSIC): 59/59 PASS; own SCF self-test PASS
- pytest of the installed copy: 686 passed, 37 skipped, 1 failed

The failure was in the test, not the program: `test_every_suggested_block_key_is_accepted[resources]` had no value for the new `%resources force_memory` key (KeyError in the test's table).

**Check of the fix, build 73cdc49.** Build 73cdc49 adds the missing value to that test and changes nothing else in the program; f66b616 → 73cdc49 differs only in tests/ and docs/. Its installer went into a second empty home (HOME=/home/claude/work/cleanhome12). There, test_card_syntaxes, test_memguard and test_amfx2c gave 24 passed, 3 skipped (slow), 0 failed. Self-test PASS; atlas verify 262 entries, 0 problems.

One earlier attempt (build 7b24e31) was invalid: two validation runs wrote to the same folder at the same time. They competed for memory, and the kernel killed processes. Both runs were stopped and discarded.

The one "not reproduced" entry is MPI SCF: mpi4pyscf (GPL) is fetched by the user and was not fetched here.

    Summary:
        63  partly reproduced
       146  reproduced
        51  absent
         1  FAILED
         1  not reproduced
      libraries differing from the tested set: 8 (listed in the report)

## Libraries that differ from the tested set (constraints/tested-versions.txt)

- imageio-ffmpeg: tested 0.6.0, installed 0.7.0
- jax: tested 0.12.1, installed 0.12.2
- jaxlib: tested 0.12.1, installed 0.12.2
- numpy: tested 2.5.3, installed 2.5.5
- pillow: tested 13.0.0.post1, installed 13.0.0
- pyyaml: tested 6.0.3, installed 6.0.5
- threadpoolctl: tested 3.7.0, installed 3.8.0
- vtk: tested 9.7.2, installed 9.7.3

## Entries

| family | item | status | claimed | command | verdict |
|---|---|---|---|---|---|
| scf | RHF | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| scf | UHF | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| scf | ROHF | delegated | E2 | parses | reproduced (E2: internal identity) |
| scf | GHF (generalized, spinor) | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| scf | DHF (four-component Dirac-Hartree-Fock) | native | E3 | parses | partly reproduced (E3: 21 passed, 1 skipped) |
| scf | RKS / UKS / GKS | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| scf | DKS (four-component Kohn-Sham) | native | E2 | parses | partly reproduced (E2: 27 passed, 5 skipped) |
| scf | ROKS | delegated | E2 | parses | reproduced (E2: internal identity) |
| scf | LDA, GGA, meta-GGA, hybrids, range-separated hybrids | delegated | E3 | parses | partly reproduced (E3: 25 passed, 1 skipped) |
| scf | Double hybrids (B2PLYP, DSD-*) | native | E2 | parses | partly reproduced (E2: 10 passed, 1 skipped) |
| scf | Dispersion D3(0/BJ/M/OP, ATM), D4 | delegated | E3 | parses | reproduced (E3: independent reference) |
| scf | Spin-DFT | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| scf | Current-DFT, ensemble DFT | absent | E0 | - | absent (nothing to reproduce) |
| scf | Orbital-free DFT | absent | E0 | - | absent (nothing to reproduce) |
| scf | Maximum-overlap method (core holes, Delta-SCF) | delegated | E3 | parses | reproduced (E3: independent reference) |
| scf | Orbital-optimized and constrained HF | absent | E0 | - | absent (nothing to reproduce) |
| scf | Semiempirical MNDO, AM1, PM3, PM6, PM7 | absent | E0 | - | absent (nothing to reproduce) |
| scf | GFN-xTB | absent | E0 | - | absent (nothing to reproduce) |
| scf | RDMFT, multicomponent DFT | absent | E0 | - | absent (nothing to reproduce) |
| scf | Initial guesses (minao, SAP, Hueckel, atom) | native | E2 | parses | partly reproduced (E2: 16 passed, 1 skipped) |
| scf | Density fitting, Cholesky, seminumerical exchange | native | E3 | parses | partly reproduced (E3: 23 passed, 1 skipped) |
| scf | SCF convergence safeguards (level shift, damping, DIIS reset, rescue) | native | E2 | parses | reproduced (E2: internal identity) |
| correlation | MP2 (RMP2, UMP2, spinor MP2) | native | E3 | parses | partly reproduced (E3: 14 passed, 3 skipped) |
| correlation | SCS-MP2, SOS-MP2 | native | E2 | parses | partly reproduced (E2: 10 passed, 1 skipped) |
| correlation | MP2.5, MP3 | native | E3 | parses | partly reproduced (E3: 10 passed, 1 skipped) |
| correlation | MP4(DQ), MP4(SDQ), MP4(SDTQ) | native | E3 | parses | partly reproduced (E3: 10 passed, 1 skipped) |
| correlation | MP5 and higher | absent | E0 | - | absent (nothing to reproduce) |
| correlation | RO-MP2 (RMP2 of Knowles et al.) | delegated | E3 | parses | reproduced (E3: independent reference) |
| correlation | MP2-F12/3C(FIX) with CABS singles | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | CCSD(T)-F12, open-shell and relativistic F12 | absent | E0 | - | absent (nothing to reproduce) |
| correlation | CASPT2 (internally contracted) | native | E3 | parses | partly reproduced (E3: 1 passed, 1 skipped) |
| correlation | NEVPT2 (strongly contracted) | native | E3 | parses | partly reproduced (E3: 3 passed, 1 skipped) |
| correlation | MS-CASPT2 and XMS-CASPT2 on SCF or SA-CASSCF orbitals (SS-SR contraction, level shift) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | QD-NEVPT2 and PC-NEVPT2 (fully internally contracted, Dyall H0) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | MS-MR contraction, extended MS-CASPT2 with rotated Fock (RMS), QD-SC-NEVPT2 | absent | E0 | - | absent (nothing to reproduce) |
| correlation | CIS | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | CISD, CISD+Q (Davidson) | native | E3 | parses | partly reproduced (E3: 10 passed, 1 skipped) |
| correlation | Truncated CI of any level: CID, CISDT, CISDTQ, CISDTQP | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | FCI | native | E3 | parses | partly reproduced (E3: 13 passed, 1 skipped) |
| correlation | Heat-bath selected CI + PT2 | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | CIPSI (selection by the second-order energy, extrapolation to E_PT2 = 0) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | ASCI and stochastic selected CI | absent | E0 | - | absent (nothing to reproduce) |
| correlation | CASCI, CASSCF, RASSCF, GASSCF | native | E3 | parses | partly reproduced (E3: 3 passed, 1 skipped) |
| correlation | MRCISD (uncontracted) | native | E2 | parses | reproduced (E2: internal identity) |
| correlation | Internally contracted MRCI | absent | E0 | - | absent (nothing to reproduce) |
| correlation | CCD, CCSD | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | CCSD(T) | native | E3 | parses | partly reproduced (E3: 5 passed, 2 skipped) |
| correlation | CCSDT, CCSDT(Q), CCSDTQ (general order) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | CCSDTQP | absent | E0 | - | absent (nothing to reproduce) |
| correlation | QCISD, QCISD(T) | native | E2 | parses | partly reproduced (E2: 10 passed, 1 skipped) |
| correlation | Brueckner CCD, BCCD(T) | delegated | E3 | parses | reproduced (E3: independent reference) |
| correlation | Coupled-pair: LCCD, LCCSD (CEPA(0)), CEPA(1), CEPA(3), ACPF, AQCC | native | E3 | parses | partly reproduced (E3: 10 passed, 1 skipped) |
| correlation | EOM-EE-CCSD (energies, transition moments) | native | E3 | - | reproduced (E3: independent reference) |
| correlation | EOM-IP/EA-CCSD, Fock-space (0,1)/(1,0) | native | E3 | - | reproduced (E3: independent reference) |
| correlation | EOM-CCSDT | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Orbital-optimized MP2 (OMP2) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | Pair CC (pCCD/AP1roG) and DOCI | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | Orbital-optimized CC, tailored CC | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Local natural orbital CCSD(T) (LNO-CCSD(T)) | delegated | E3 | parses | reproduced (E3: independent reference) |
| correlation | PNO-LMP2 (pair natural orbitals, Delta E_PNO, pair prescreening) | native | E2 | parses | reproduced (E2: internal identity) |
| correlation | DLPNO-CCSD(T) (domain-based) and open-shell local CC | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Frozen natural orbitals / spinors | native | E2 | parses | reproduced (E2: internal identity) |
| correlation | Multireference coupled cluster | absent | E0 | - | absent (nothing to reproduce) |
| correlation | DMRG (MPS/MPO) | delegated | E3 | parses | reproduced (E3: independent reference) |
| correlation | Tree tensor networks, PEPS, tensor hypercontraction | absent | E0 | - | absent (nothing to reproduce) |
| correlation | DMET, one-shot and self-consistent (FCI impurity solver) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | Local active space (LAS) and DMET with CC/DMRG solvers | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Automatic active-space selection | partial | E3 | parses | reproduced (E3: independent reference) |
| correlation | Phaseless AFQMC (RHF/UHF trial) with blocking error bars | delegated | E3 | parses | reproduced (E3: independent reference) |
| correlation | Initiator FCIQMC (integer walkers, shift and projected energy) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | VMC and fixed-node DMC (Slater-Jastrow, tau -> 0) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | RMC, stochastic CC, multideterminant and backflow QMC | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Orbital-optimized DOCI (seniority-zero geminals, Newton orbital steps) | native | E3 | parses | partly reproduced (E3: 6 passed, 1 skipped) |
| relativity | Kramers-paired spinor geminals: two-component (X2C-1e) spinor DOCI with spin-orbit coupling | native | E3 | parses | partly reproduced (E3: 6 passed, 1 skipped) |
| correlation | Geminals beyond AP1roG (AGP, APSG); NOFT; density-matrix functionals | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Multiconfiguration pair-density functional theory (MC-PDFT) | delegated | E2 | parses | reproduced (E2: internal identity) |
| correlation | Direct RPA correlation energy | delegated | E2 | parses | reproduced (E2: internal identity) |
| correlation | G0W0 and evGW quasiparticle energies | delegated | E2 | parses | reproduced (E2: internal identity) |
| correlation | Fully self-consistent and quasiparticle self-consistent GW (scGW, qsGW) | absent | E0 | - | absent (nothing to reproduce) |
| correlation | GW-BSE excitations (BSE@G0W0) | delegated | E2 | parses | reproduced (E2: internal identity) |
| correlation | ADC(2), ADC(2)-X, ADC(3): IP, EA, EE, CVS-IP | delegated | E2 | parses | reproduced (E2: internal identity) |
| correlation | AGF2 (auxiliary second-order Green's function) | delegated | E2 | parses | reproduced (E2: internal identity) |
| correlation | Particle-particle RPA (correlation, double ionization/addition, excitations from N-2) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | RPA + SOSEX (ring CCD) | native | E3 | parses | reproduced (E3: independent reference) |
| correlation | Second Born self-energy (GF2) beyond AGF2 | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Dynamical mean-field theory | absent | E0 | - | absent (nothing to reproduce) |
| correlation | Static/dynamic correlation diagnostics (T1, D1, D2, NOON) | native | E2 | parses | partly reproduced (E2: 10 passed, 1 skipped) |
| correlation | Relativistic correlation (2c, 4c no-pair) | native | E3 | parses | partly reproduced (E3: 13 passed, 1 skipped) |
| relativity | Nonrelativistic Schroedinger | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| relativity | First-order Pauli corrections (mass-velocity, Darwin) | native | E3 | parses | partly reproduced (E3: 3 passed, 1 skipped) |
| relativity | Breit-Pauli spin-orbit mean field (SOMF, perturbative) | native | E3 | parses | reproduced (E3: independent reference) |
| relativity | Douglas-Kroll-Hess DKH1-DKH5 (scalar) | native | E3 | parses | partly reproduced (E3: 15 passed, 4 skipped) |
| relativity | ZORA scalar and spin-orbit | native | E3 | parses | partly reproduced (E3: 3 passed, 1 skipped) |
| relativity | Spin-free X2C-1e | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| relativity | X2C-1e with spin-orbit | native | E3 | parses | partly reproduced (E3: 22 passed, 1 skipped) |
| relativity | amfX2C and eamfX2C: two-electron scalar and spin-orbit picture-change corrections from atomic 4c densities | native | E3 | parses | partly reproduced (E3: 1 passed, 3 skipped) |
| relativity | Screened-nucleus spin-orbit (SNSO) | native | E2 | parses | reproduced (E2: internal identity) |
| relativity | BSS, IOTC | absent | E0 | - | absent (nothing to reproduce) |
| relativity | Dirac-Coulomb | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| relativity | Dirac-Coulomb-Gaunt | native | E2 | parses | partly reproduced (E2: 11 passed, 4 skipped) |
| relativity | Dirac-Coulomb-Breit | native | E2 | parses | partly reproduced (E2: 11 passed, 4 skipped) |
| relativity | Frequency-dependent (retarded) Breit | absent | E0 | - | absent (nothing to reproduce) |
| relativity | Effective QED: Uehling, Flambaum-Ginges self-energy, Wichmann-Kroll | native | E3 | parses | reproduced (E3: independent reference) |
| relativity | Finite nucleus: Gaussian and Fermi | native | E3 | parses | reproduced (E3: independent reference) |
| relativity | Nuclear recoil (normal and specific mass shifts) | native | E3 | parses | reproduced (E3: independent reference) |
| relativity | Nuclear polarization | absent | E0 | - | absent (nothing to reproduce) |
| relativity | Picture-change corrections of operators and densities | native | E3 | - | reproduced (E3: independent reference) |
| relativity | Superheavy elements Z = 119-172 | native | E3 | parses | reproduced (E3: independent reference) |
| relativity | Factorial decomposition of relativistic effects (SR, SO1, SO2, 4c, Gaunt, Breit) | native | E2 | - | reproduced (E2: internal identity) |
| relativity | Spin-orbit in correlated and excited states | native | E3 | parses | partly reproduced (E3: 12 passed, 1 skipped) |
| relativity | Spin-orbit in NMR shielding (four-component DHF, all orders) | delegated | E3 | parses | reproduced (E3: independent reference) |
| relativity | Interfaces to DIRAC and ReSpect | absent | E0 | - | absent (nothing to reproduce) |
| basis | Gaussian bases of the Basis Set Exchange (Pople, cc, def2, ANO, Dyall, x2c, -DK), offline | native | E2 | parses | reproduced (E2: internal identity) |
| basis | Decontracted bases, kinetic balance (RKB) of contracted bases | native | E2 | parses | reproduced (E2: internal identity) |
| basis | User bases (ORCA newgto, NWChem, Gaussian files) | native | E2 | - | partly reproduced (E2: 26 passed, 4 skipped) |
| basis | GIAO (London orbitals) | native | E3 | parses | partly reproduced (E3: 12 passed, 1 skipped) |
| basis | Auxiliary bases for RI/DF | delegated | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| basis | Complete-basis-set extrapolation (X^-3, power, Karton-Martin, Feller) | native | E3 | parses | reproduced (E3: independent reference) |
| basis | Counterpoise correction of BSSE (Boys-Bernardi) | native | E2 | parses | reproduced (E2: internal identity) |
| basis | Slater-type orbitals, numerical atomic orbitals | absent | E0 | - | absent (nothing to reproduce) |
| basis | Plane waves, wavelets, finite elements, real-space grids | absent | E0 | - | absent (nothing to reproduce) |
| basis | Explicitly correlated (F12) bases | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | IR: harmonic frequencies, normal modes, intensities | native | E2 | parses | partly reproduced (E2: 16 passed, 4 skipped) |
| spectroscopy | Raman activities | native | E2 | parses | reproduced (E2: internal identity) |
| spectroscopy | UV-Vis: TDHF/TDDFT (RPA, TDA), singlets/triplets, spin-orbit | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Fluorescence (excited-state minimum, emission, Stokes shift, radiative rate); T1 emission energy | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Phosphorescence rates (SOMF couplings, TDA states, first-order perturbation; SO-CIS check) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | NMR shielding (GIAO), NICS | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Orbital NMR shielding of open shells (UHF/UKS, GIAO) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Frequency-dependent magnetizability (TDHF/RPA, common gauge) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Paramagnetic NMR shielding (orbital + contact + pseudocontact, ZFS for S > 1/2) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | NMR spin-spin couplings | delegated | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Relativistic NMR shielding: four-component DHF, restricted magnetic balance, London orbitals | delegated | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Four-component DKS NMR shielding (London orbitals, RMB, XC basis terms, multicollinear kernel) | native | E2 | parses | partly reproduced (E2: 2 passed, 3 skipped) |
| spectroscopy | Two-component (X2C-1e) NMR shielding by finite fields with field-dependent decoupling | native | E2 | parses | partly reproduced (E2: 1 passed, 1 skipped) |
| spectroscopy | Relativistic spin-spin couplings, Gaunt/Breit NMR, correlated relativistic NMR | absent | E0 | - | absent (nothing to reproduce) |
| spectroscopy | EPR g tensor (four-component Kramers doublets) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | EPR hyperfine A tensor (four-component) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Zero-field splitting (spin-spin part) | partial | E2 | parses | reproduced (E2: internal identity) |
| spectroscopy | Moessbauer: quadrupole splitting (EFG) | native | E2 | parses | reproduced (E2: internal identity) |
| spectroscopy | Electronic circular dichroism (rotatory strengths, length and velocity forms) | delegated | E2 | parses | reproduced (E2: internal identity) |
| spectroscopy | VCD, ROA | absent | E0 | - | absent (nothing to reproduce) |
| spectroscopy | XPS core binding energies (Delta-SCF/MOM, CVS-ADC(2)) | delegated | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | XAS (CVS-TDA/TDDFT) and XES (core-hole ground-state-orbital model) | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | PES: ionization energies (EOM-IP, delta-SCF) | native | E3 | - | reproduced (E3: independent reference) |
| spectroscopy | EELS, THz | absent | E0 | - | absent (nothing to reproduce) |
| spectroscopy | Rotational constants | native | E3 | parses | reproduced (E3: independent reference) |
| spectroscopy | Magnetically induced current density (GIAO), plane integrals, 2D/3D maps | native | E2 | parses | partly reproduced (E2: 6 passed, 1 skipped) |
| spectroscopy | Current density of open shells (UHF) and its spin part | partial | E2 | parses | partly reproduced (E2: 6 passed, 1 skipped) |
| spectroscopy | Scalar-relativistic current density (sfX2C, DKH) | native | E2 | parses | partly reproduced (E2: 6 passed, 1 skipped) |
| spectroscopy | Four-component induced current density (RMB, London spinors, spin-orbit to all orders) | native | E3 | parses | partly reproduced (E3: 10 passed, 3 skipped) |
| spectroscopy | Current density of excited states, frequency-dependent J(omega), two-component current | absent | E0 | - | absent (nothing to reproduce) |
| topology | QTAIM: critical points, bond paths, basins, properties (four-component, X2C, NR) | native | E3 | parses | reproduced (E3: independent reference) |
| topology | IQA (nonrelativistic) | native | E2 | parses | partly reproduced (E2: 9 passed, 3 skipped) |
| topology | Relativistic IQA: four-component Dirac-Hartree-Fock | native | E3 | parses | reproduced (E3: independent reference) |
| topology | IQA of X2C/DKH/ZORA and Dirac-Kohn-Sham states | absent | E0 | - | absent (nothing to reproduce) |
| topology | ELF topology (attractors, basins, synaptic order) | native | E2 | parses | partly reproduced (E2: 2 passed, 1 skipped) |
| topology | LOL, NCI/RDG, IRI, IGMH, MEP | native | E2 | parses | reproduced (E2: internal identity) |
| topology | Natural bond orbitals: Lewis structure, hybrids, E(2) | native | E3 | parses | reproduced (E3: independent reference) |
| topology | IAO/IBO | native | E3 | parses | reproduced (E3: independent reference) |
| topology | AdNDP, ELI-D | absent | E0 | - | absent (nothing to reproduce) |
| topology | Laplacian of the density, source function, stress tensor | native | E2 | - | reproduced (E2: internal identity) |
| topology | Delocalization, multicenter and aromaticity indices (DI, MCI, Iring, PDI, HOMA) | native | E2 | parses | reproduced (E2: internal identity) |
| topology | Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network | native | E2 | parses | partly reproduced (E2: 4 passed, 1 skipped) |
| topology | Charges: Mulliken, NPA, Hirshfeld, VDD, CHELPG, MSK, QTAIM | native | E3 | parses | reproduced (E3: independent reference) |
| topology | Loewdin charges (all Hamiltonians, 4c layout) | native | E3 | parses | reproduced (E3: independent reference) |
| topology | CM5 charges (Hirshfeld mapped by Charge Model 5) | native | E3 | parses | reproduced (E3: independent reference) |
| topology | Iterative Hirshfeld (Hirshfeld-I) charges | native | E3 | parses | reproduced (E3: independent reference) |
| topology | Becke fuzzy-atom populations | partial | E2 | - | reproduced (E2: internal identity) |
| topology | Conceptual DFT: Fukui functions (condensed, on a grid) | native | E2 | parses | reproduced (E2: internal identity) |
| topology | Conceptual DFT: chemical potential, hardness, softness, electrophilicity, local softness | native | E2 | parses | reproduced (E2: internal identity) |
| topology | Conceptual DFT: dN_max, electrodonating/electroaccepting powers, nucleofugality, electrofugality | native | E2 | parses | reproduced (E2: internal identity) |
| topology | Conceptual DFT: dual descriptor, philicity, relative electro/nucleophilicity, Parr functions, frontier-orbital Fukui, Koopmans variants | native | E2 | parses | reproduced (E2: internal identity) |
| topology | Conceptual DFT: condensed linear response function, Fukui potential | native | E3 | parses | reproduced (E3: independent reference) |
| topology | Conceptual DFT: hardness kernel eta(r, r'), non-condensed response | absent | E0 | - | absent (nothing to reproduce) |
| topology | SAPT0 (all terms: elst10, exch10 S^inf and S^2, ind20,r, exch-ind20,r, delta HF, disp20, exch-disp20) | native | E3 | parses | reproduced (E3: independent reference) |
| topology | ALMO-EDA, ETS-NOCV, higher-order SAPT (SAPT2+, open-shell SAPT) | absent | E0 | - | absent (nothing to reproduce) |
| topology | Bond analysis of dimers (all AIMAll properties, Ehrenfest/Feynman forces) | native | E2 | parses | reproduced (E2: internal identity) |
| extended | Molecules, ions, radicals, complexes, clusters | native | E3 | parses | partly reproduced (E3: 16 passed, 1 skipped) |
| extended | Crystals, slabs, chains (1D/2D/3D) with Gaussian orbitals and GTH pseudopotentials: HF and KS with k-point sampling | delegated | E3 | parses | reproduced (E3: independent reference) |
| extended | Band structures and densities of states | delegated | E2 | parses | reproduced (E2: internal identity) |
| extended | Wannier functions, electron-phonon coupling in solids, band topology | absent | E0 | - | absent (nothing to reproduce) |
| extended | Periodic MP2 (k points) and DFT+U | delegated | E3 | parses | reproduced (E3: independent reference) |
| extended | Periodic CCSD (k points) | delegated | E3 | parses | reproduced (E3: independent reference) |
| extended | Periodic GW/BSE, periodic EOM-CC | absent | E0 | - | absent (nothing to reproduce) |
| dynamics | Born-Oppenheimer MD (velocity Verlet), Bussi and Berendsen thermostats | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Fewest-switches surface hopping and Ehrenfest dynamics (two-state models), exact wave packets | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Nonadiabatic dynamics on ab initio curves (FCI + finite-difference-overlap couplings, diatomics) | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Multidimensional surface hopping (any dimension; EDC decoherence); on-the-fly SA-CASSCF couplings | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Car-Parrinello MD | absent | E0 | - | absent (nothing to reproduce) |
| dynamics | Path-integral MD (PILE thermostat, normal modes), centroid-virial kinetic energy | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Ring-polymer MD rates, MCTDH | absent | E0 | - | absent (nothing to reproduce) |
| dynamics | Reactivity along the reaction path: reaction force, reaction electronic flux, reaction works, profiles of mu, eta, omega, charges and Fukui functions | native | E2 | parses | reproduced (E2: internal identity) |
| dynamics | Real-time TDHF/TDDFT (fixed nuclei): kick spectra, laser pulses, time-dependent charges, populations and frontier descriptors | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Classical MD of rigid TIP3P water (RATTLE, NVE / stochastic velocity rescaling), g_OO(r) | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | General force fields for organic molecules (MMFF94/94s, UFF) and their MD | delegated | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Biomolecular force fields (AMBER/CHARMM), PME, enhanced sampling, FEP/TI | absent | E0 | - | absent (nothing to reproduce) |
| dynamics | Transition-state search (P-RFO, Bofill) | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | NEB with climbing image (QST2/QST3) | native | E2 | parses | reproduced (E2: internal identity) |
| dynamics | Intrinsic reaction coordinate | native | E2 | parses | reproduced (E2: internal identity) |
| dynamics | Reaction networks: master equation (exact), rate equations, kinetic Monte Carlo, time scales | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Canonical variational TST along the IRC (projected Hessians) | native | E3 | parses | partly reproduced (E3: 3 passed, 1 skipped) |
| dynamics | Double-ended growing-string method with climbing node | native | E2 | parses | reproduced (E2: internal identity) |
| dynamics | Multidimensional nuclear tunnelling along the IRC: zero- and small-curvature (ZCT, SCT) | native | E2 | parses | partly reproduced (E2: 3 passed, 1 skipped) |
| dynamics | One-dimensional tunnelling: exact quantum kappa, uniform semiclassical kappa, ring-polymer instanton | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | RPMD rate theory (Bennett-Chandler, centroid PMF by exact free-ring-polymer sampling) | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Multidimensional ring-polymer instanton (N beads, D dimensions, fluctuation prefactor) | native | E3 | - | reproduced (E3: independent reference) |
| dynamics | Exact 2D quantum cumulative reaction probability and thermal rate (coupled channels) | native | E3 | - | reproduced (E3: independent reference) |
| dynamics | RPMD in D dimensions (planar centroid surface, mean-force integration, MCMC, recrossing) | native | E2 | - | reproduced (E2: internal identity) |
| dynamics | Semiclassical transition-state theory (SCTST): VPT2 at the saddle point, Miller's multidimensional anharmonic transmission | native | E3 | parses | partly reproduced (E3: 2 passed, 1 skipped) |
| dynamics | Large-curvature tunnelling (straight lines) and muOMT along the IRC | native | E2 | parses | reproduced (E2: internal identity) |
| dynamics | On-the-fly molecular RPMD (interpolated bimolecular dividing surfaces), quantum instanton | absent | E0 | - | absent (nothing to reproduce) |
| dynamics | Electron-transfer rates: Marcus, Marcus-Levich-Jortner, exact golden rule of displaced oscillators, Landau-Zener transmission and adiabaticity, McConnell superexchange | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Electronic couplings: two-state splitting and generalized Mulliken-Hush from SA-CASSCF/NEVPT2 | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | CDFT/FODFT couplings, PCET rates, spin-vibronic and SOC-mediated electron transfer | absent | E0 | - | absent (nothing to reproduce) |
| dynamics | Relativistic scattering and tunnelling: one-dimensional Dirac equation, stationary (transfer matrix) and time-dependent (split operator), transmission, reflection, Klein regime | native | E3 | parses | partly reproduced (E3: 10 passed, 1 skipped) |
| dynamics | Transition-state theory rate constants; Wigner and Eckart tunnelling | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Bond scans (dissociation curves) | native | E2 | parses | partly reproduced (E2: 4 passed, 1 skipped) |
| dynamics | Genetic algorithm for clusters | native | E3 | parses | reproduced (E3: independent reference) |
| dynamics | Docking (Lamarckian GA, quantum rescoring) | native | E2 | parses | reproduced (E2: internal identity) |
| environment | C-PCM, COSMO, IEF-PCM, SS(V)PE | native | E3 | parses | reproduced (E3: independent reference) |
| environment | SMD solvation free energies | delegated | E4 | parses | reproduced (E4: independent reference; the benchmark campaign is a separate tool) |
| environment | COSMO-RS family: COSMO-SAC 2002 and COSMO-SAC-dsp activity coefficients | native | E4 | parses | reproduced (E4: independent reference; the benchmark campaign is a separate tool) |
| environment | Electrostatic embedding (point charges, QM/MM without the MM part) | native | E2 | parses | reproduced (E2: internal identity) |
| environment | ONIOM2 with hydrogen link atoms (any two PySCF levels) | native | E3 | parses | reproduced (E3: independent reference) |
| environment | QM/MM electrostatic embedding in TIP3P water | native | E3 | parses | reproduced (E3: independent reference) |
| environment | QM/MM with general force fields, polarizable MM, QM/MM MD | absent | E0 | - | absent (nothing to reproduce) |
| environment | Frozen-density embedding | native | E2 | parses | partly reproduced (E2: 3 passed, 1 skipped) |
| environment | Density matrix embedding theory (one-shot, FCI impurity solver, chemical-potential fit) | native | E2 | parses | reproduced (E2: internal identity) |
| environment | Polarizable embedding, Green's-function embedding | absent | E0 | - | absent (nothing to reproduce) |
| environment | Uniform electric field (all Hamiltonians, before decoupling) | native | E2 | parses | reproduced (E2: internal identity) |
| properties | Dipole moment (finite field, all Hamiltonians) | native | E3 | parses | reproduced (E3: independent reference) |
| properties | Static polarizability (analytic and finite field) | native | E3 | parses | reproduced (E3: independent reference) |
| properties | Static first hyperpolarizability beta | delegated | E2 | parses | reproduced (E2: internal identity) |
| properties | Molecular electron-phonon couplings | delegated | E2 | parses | reproduced (E2: internal identity) |
| properties | Electric field gradients (NR, X2C, 4c) | native | E2 | parses | reproduced (E2: internal identity) |
| properties | Magnetizability (GIAO) | delegated | E3 | parses | reproduced (E3: independent reference) |
| properties | Orbital-relaxed correlated properties (MP2, CCSD) | native | E3 | - | partly reproduced (E3: 4 passed, 2 skipped) |
| properties | Geometry optimization (any level) | native | E2 | parses | partly reproduced (E2: 26 passed, 4 skipped) |
| properties | Thermochemistry (ZPE, H, S, G; RRHO) | native | E3 | parses | reproduced (E3: independent reference) |
| properties | Equilibrium constants K_p, K_c from thermochemistry | native | E2 | parses | reproduced (E2: internal identity) |
| properties | Solubility | absent | E0 | - | absent (nothing to reproduce) |
| properties | Natural orbitals and occupations | native | E2 | parses | partly reproduced (E2: 26 passed, 4 skipped) |
| ml | Gaussian-process potential-energy surfaces (Matern-5/2 ARD, analytic forces) | native | E3 | parses | reproduced (E3: independent reference) |
| ml | Neural-network potentials, neural wave functions, ML functionals | absent | E0 | - | absent (nothing to reproduce) |
| ml | Active learning and uncertainty quantification of GP surfaces | native | E3 | parses | reproduced (E3: independent reference) |
| ml | Bayesian optimization of geometries or parameters | absent | E0 | - | absent (nothing to reproduce) |
| ml | Quantum computing: Jordan-Wigner qubit Hamiltonian, Pauli strings, VQE-UCCSD, phase estimation (exact state-vector simulation) | native | E3 | parses | reproduced (E3: independent reference) |
| data | Wave-function files: Molden, WFX/WFN, cube, CATRINA checkpoints | native | E3 | parses | partly reproduced (E3: 59 passed, 4 skipped) |
| data | Readers of ORCA .gbw and other programs' files | native | E3 | parses | reproduced (E3: independent reference) |
| data | QCSchema output (AtomicResult of catrina-scf results) | native | E3 | parses | reproduced (E3: independent reference) |
| data | TREXIO export of any wave function CATRINA reads | delegated | E3 | parses | reproduced (E3: independent reference) |
| data | Per-result certificate (what was checked and what was not) | partial | E2 | parses | reproduced (E2: internal identity) |
| data | Memory guard and admission: orderly stop instead of a crash, suggested memory, forced runs | native | E2 | parses | reproduced (E2: internal identity) |
| data | Reproducible validation of the atlas on an installation (catrina-validate: report per entry) | native | E2 | parses | partly reproduced (E2: 3 passed, 1 skipped) |
| data | Input cards in three spellings: ORCA-style keywords, CATRINA keywords (%options), YAML/JSON | native | E2 | parses | FAILED (1 test(s)) |
| data | Exact one-electron Dirac and QED references | native | E3 | - | reproduced (E3: independent reference) |
| data | Platform check: atlas, self-test, validation, environment and a scheduler round trip in one archive | native | E2 | parses | reproduced (E2: internal identity) |
| data | Distributed-memory (MPI) SCF of one molecule over several nodes (RHF/UHF/RKS/UKS) | delegated | E3 | parses | not reproduced (all tests skipped) |
| data | MPI-distributed correlated methods and GPU kernels beyond J/K and QTAIM density products | absent | E0 | - | absent (nothing to reproduce) |
| data | Benchmark sets from ACCDB (GMTKN55, W4-11/W4-17, MGCDB84, Minnesota): fetch, run, statistics | native | E4 | parses | reproduced (E4: independent reference; the benchmark campaign is a separate tool) |
| data | NIST CCCBDB comparisons, WTMAD-2 over all of GMTKN55 | absent | E0 | - | absent (nothing to reproduce) |

## Why tests were skipped

- RHF: slow test: use --run-slow
- UHF: slow test: use --run-slow
- GHF (generalized, spinor): slow test: use --run-slow
- DHF (four-component Dirac-Hartree-Fock): slow test: use --run-slow
- RKS / UKS / GKS: slow test: use --run-slow
- DKS (four-component Kohn-Sham): slow test: use --run-slow
- LDA, GGA, meta-GGA, hybrids, range-separated hybrids: slow test: use --run-slow
- Double hybrids (B2PLYP, DSD-*): slow test: use --run-slow
- Spin-DFT: slow test: use --run-slow
- Initial guesses (minao, SAP, Hueckel, atom): slow test: use --run-slow
- Density fitting, Cholesky, seminumerical exchange: slow test: use --run-slow
- MP2 (RMP2, UMP2, spinor MP2): slow test: use --run-slow
- SCS-MP2, SOS-MP2: slow test: use --run-slow
- MP2.5, MP3: slow test: use --run-slow
- MP4(DQ), MP4(SDQ), MP4(SDTQ): slow test: use --run-slow
- CASPT2 (internally contracted): slow test: use --run-slow
- NEVPT2 (strongly contracted): slow test: use --run-slow
- CISD, CISD+Q (Davidson): slow test: use --run-slow
- FCI: slow test: use --run-slow
- CASCI, CASSCF, RASSCF, GASSCF: slow test: use --run-slow
- CCSD(T): slow test: use --run-slow
- QCISD, QCISD(T): slow test: use --run-slow
- Coupled-pair: LCCD, LCCSD (CEPA(0)), CEPA(1), CEPA(3), ACPF, AQCC: slow test: use --run-slow
- Orbital-optimized DOCI (seniority-zero geminals, Newton orbital steps): slow test: use --run-slow
- Kramers-paired spinor geminals: two-component (X2C-1e) spinor DOCI with spin-orbit coupling: slow test: use --run-slow
- Static/dynamic correlation diagnostics (T1, D1, D2, NOON): slow test: use --run-slow
- Relativistic correlation (2c, 4c no-pair): slow test: use --run-slow
- Nonrelativistic Schroedinger: slow test: use --run-slow
- First-order Pauli corrections (mass-velocity, Darwin): slow test: use --run-slow
- Douglas-Kroll-Hess DKH1-DKH5 (scalar): slow test: use --run-slow
- ZORA scalar and spin-orbit: slow test: use --run-slow
- Spin-free X2C-1e: slow test: use --run-slow
- X2C-1e with spin-orbit: slow test: use --run-slow
- amfX2C and eamfX2C: two-electron scalar and spin-orbit picture-change corrections from atomic 4c densities: slow test: use --run-slow
- Dirac-Coulomb: slow test: use --run-slow
- Dirac-Coulomb-Gaunt: slow test: use --run-slow
- Dirac-Coulomb-Breit: slow test: use --run-slow
- Spin-orbit in correlated and excited states: slow test: use --run-slow
- User bases (ORCA newgto, NWChem, Gaussian files): slow test: use --run-slow
- GIAO (London orbitals): slow test: use --run-slow
- Auxiliary bases for RI/DF: slow test: use --run-slow
- IR: harmonic frequencies, normal modes, intensities: slow test: use --run-slow
- Four-component DKS NMR shielding (London orbitals, RMB, XC basis terms, multicollinear kernel): slow test: use --run-slow
- Two-component (X2C-1e) NMR shielding by finite fields with field-dependent decoupling: slow test: use --run-slow
- Magnetically induced current density (GIAO), plane integrals, 2D/3D maps: slow test: use --run-slow
- Current density of open shells (UHF) and its spin part: slow test: use --run-slow
- Scalar-relativistic current density (sfX2C, DKH): slow test: use --run-slow
- Four-component induced current density (RMB, London spinors, spin-orbit to all orders): slow test: use --run-slow
- IQA (nonrelativistic): slow test: use --run-slow
- ELF topology (attractors, basins, synaptic order): slow test: use --run-slow
- Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network: slow test: use --run-slow
- Molecules, ions, radicals, complexes, clusters: slow test: use --run-slow
- Canonical variational TST along the IRC (projected Hessians): slow test: use --run-slow
- Multidimensional nuclear tunnelling along the IRC: zero- and small-curvature (ZCT, SCT): slow test: use --run-slow
- Semiclassical transition-state theory (SCTST): VPT2 at the saddle point, Miller's multidimensional anharmonic transmission: slow test: use --run-slow
- Relativistic scattering and tunnelling: one-dimensional Dirac equation, stationary (transfer matrix) and time-dependent (split operator), transmission, reflection, Klein regime: slow test: use --run-slow
- Bond scans (dissociation curves): slow test: use --run-slow
- Frozen-density embedding: slow test: use --run-slow
- Orbital-relaxed correlated properties (MP2, CCSD): slow test: use --run-slow
- Geometry optimization (any level): slow test: use --run-slow
- Natural orbitals and occupations: slow test: use --run-slow
- Wave-function files: Molden, WFX/WFN, cube, CATRINA checkpoints: slow test: use --run-slow
- Reproducible validation of the atlas on an installation (catrina-validate: report per entry): the manual sources (tools/compendium.py, docs/methods) are not part of this installation
- Distributed-memory (MPI) SCF of one molecule over several nodes (RHF/UHF/RKS/UKS): needs mpirun, mpi4py and mpi4pyscf (catrina-mpi fetch)

## Failures

- Input cards in three spellings: ORCA-style keywords, CATRINA keywords (%options), YAML/JSON: test_every_suggested_block_key_is_accepted[resources]

What this report does and does not show: a reproduced E3 entry means the named tests, with their systems, basis sets and Hamiltonians, agreed with their independent references on this computer. It does not certify the method for every element, spin state, Hamiltonian or size.
