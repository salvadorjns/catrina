# CATRINA capability dossier

One record per atlas entry: where the code is, how it is run, what it needs, where it stops, what evidence it has, the state measured on the last validation run on an installation, and what has to be done.

## Repairs by kind

- for E4: 144
- only internal identities: 75
- not implemented: 51
- none known (E4): 3
- the missing part (see the restrictions) is not implemented: 1

## Electronic-structure foundations: Hartree-Fock, Kohn-Sham, DFT

### RHF

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis def2-svp`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: own SCF (scf_native); agrees with PySCF to 1e-10 Eh
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### UHF

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method uhf --basis def2-svp`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### ROHF

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods rohf mol.xyz --multiplicity 3`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: PySCF ROHF (nr, sfx2c1e): <S^2> = S(S+1) exactly, E(ROHF) > E(UHF)
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### GHF (generalized, spinor)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method ghf --basis def2-svp`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### DHF (four-component Dirac-Hartree-Fock)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --basis dyall-v2z`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/basis_registry.py, src/catrina/nuclear.py, src/catrina/validation_radial_dirac.py, src/catrina/engine/core.py
- dependencies: basis_set_exchange, cupy, gpu4pyscf, pyscf, rdkit
- restrictions: own 4c SCF (scf_dirac); one-electron ions against the radial Dirac equation
- tests: test_scf_native, test_superheavy_dirac, test_dirac_kinetic_balance
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RKS / UKS / GKS

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rks --xc pbe0 --basis def2-svp`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: functionals from libxc through PySCF's numint
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### DKS (four-component Kohn-Sham)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dks --xc pbe0 --basis dyall-v2z`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/dkh.py, src/catrina/validation_radial_dirac.py, src/catrina/nuclear_qed.py, src/catrina/nuclear.py, src/catrina/electronic_state.py, src/catrina/geometry.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native, test_hamiltonians
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### ROKS

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods roks mol.xyz --multiplicity 3 --xc pbe0`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: PySCF ROKS; the same checks as ROHF
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### LDA, GGA, meta-GGA, hybrids, range-separated hybrids

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rks --xc wb97x`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/response.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: libxc through PySCF numint, in CATRINA's own SCF
- tests: test_scf_native, test_response
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Double hybrids (B2PLYP, DSD-*)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rks --xc b2plyp --basis def2-svp`
- code: src/catrina/scf_cli.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: PT2 term of correlation.double_hybrid_pt2
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Dispersion D3(0/BJ/M/OP, ATM), D4

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rks --xc pbe0 --dispersion d3bj`
- code: src/catrina/scf_cli.py
- dependencies: pyscf, pyscf.dispersion
- restrictions: simple-dftd3 / dftd4 through pyscf-dispersion; the upstream test-suite energies of B3LYP-D3(BJ), r2SCAN-D3(BJ) and r2SCAN-D4 reproduced to 1e-7 Eh with CATRINA's parameter choice
- tests: test_dispersion
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Spin-DFT

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method uks --xc pbe0`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: = UKS
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Current-DFT, ensemble DFT

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Orbital-free DFT

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: kinetic-energy functionals are not planned: CATRINA is orbital-based
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Maximum-overlap method (core holes, Delta-SCF)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-methods xps mol.xyz --atom 1`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: water O 1s: Delta-SCF 538.9 eV against 539.9 eV gas phase; Koopmans 559 eV
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Orbital-optimized and constrained HF

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Semiempirical MNDO, AM1, PM3, PM6, PM7

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: use MOPAC; not planned
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### GFN-xTB

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: candidate: delegation to tblite for prescreening (GA, conformers)
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### RDMFT, multicomponent DFT

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Initial guesses (minao, SAP, Hueckel, atom)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --guess sap`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Density fitting, Cholesky, seminumerical exchange

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --eri cd`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/integral_store.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native, test_cholesky_4c, test_integral_store
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### SCF convergence safeguards (level shift, damping, DIIS reset, rescue)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dks --xc pbe --basis dyall-v2z`
- code: src/catrina/scf_cli.py, src/catrina/currents.py, src/catrina/engine/ccsd_factorized.py, src/catrina/integrals_lowrank.py, src/catrina/plot_studio.py, src/catrina/capabilities.py, src/catrina/examples.py, src/catrina/iqa.py, src/catrina/electronic_state.py, src/catrina/integral_store.py, src/catrina/field_images.py, src/catrina/dkh.py, src/catrina/scf_dirac.py
- dependencies: numba, pyscf
- restrictions: -
- tests: test_audit_fixes
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

## Electron correlation

### MP2 (RMP2, UMP2, spinor MP2)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp2`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/correlated_properties.py, src/catrina/programs.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_correlated_properties, test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### SCS-MP2, SOS-MP2

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation scs-mp2`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### MP2.5, MP3

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp3`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MP4(DQ), MP4(SDQ), MP4(SDTQ)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp4`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MP5 and higher

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: FCI/CCSDTQ give the converged limit for small systems
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### RO-MP2 (RMP2 of Knowles et al.)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-methods romp2 mol.xyz --multiplicity 2`
- code: src/catrina/methods_extra.py, src/catrina/oomp2.py
- dependencies: pyscf
- restrictions: PySCF ROMP2 = CATRINA's own orbital-invariant route (non-canonical functional + singles) to 1e-12 Eh for OH
- tests: test_oomp2
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MP2-F12/3C(FIX) with CABS singles

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz-f12 --frozen-core auto --correlation mp2-f12`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/f12.py, src/catrina/f12_open.py
- dependencies: pyscf
- restrictions: exact Slater geminal (libcint built with its F12 integrals by catrina-f12 build: git + cmake); water/cc-pVDZ-F12: MP2 and CABS singles = Psi4/MPQC4 to 1e-10, F12 doubles 4e-5 Eh from Psi4 (its 6-Gaussian fit); Ne frozen core -0.3197 Eh at QZ-F12 against the -0.320 limit; closed-shell rhf, nonrelativistic only
- tests: test_f12
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Open-shell MP2-F12/3C(FIX): UHF and semicanonical ROHF (RMP2-F12) references, SP geminal

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf oh.xyz --basis cc-pvtz-f12 --multiplicity 2 --method uhf --correlation mp2-f12 --frozen-core 1`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/f12.py, src/catrina/f12_open.py
- dependencies: pyscf
- restrictions: catrina.f12_open: every closed-shell intermediate per spin block of the two electrons; with the spin-flip geminal on an RHF reference = the closed-shell code to 1e-14 Eh (MP2, F12 doubles, CABS singles); frozen-core correlation against MP2 CBS(aug-cc-pVQZ/5Z), cc-pVTZ-F12: OH +1.33, CH2 +0.19, N +0.48 mEh (UHF), +1.33, +0.13, +0.39 (ROHF vs ROMP2); the SP ansatz (no spin flip, needed for different alpha/beta orbitals) leaves 1.34 mEh for H2O at TZ where the spin-adapted one leaves 0.00; validation/f12/open_shell_mp2f12.json
- tests: test_f12
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Scalar-relativistic MP2-F12 (sfX2C-1e)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --hamiltonian sfx2c1e --basis cc-pvtz-f12 --correlation mp2-f12`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/f12.py, src/catrina/f12_open.py
- dependencies: pyscf
- restrictions: one sfX2C-1e matrix in the OBS + RI basis, SCF redone with its OBS block; the CABS singles equal the OBS -> OBS+RI lowering of the X2C-HF energy (Ar/cc-pVDZ-F12: -81.4 vs -81.9 mEh: the non-relativistically contracted core); relativistic shift of the Ar valence MP2 correlation: -0.18 (DZ-F12), -0.14 (TZ-F12) against -0.21 mEh at CBS(aug-cc-pVQZ/5Z-DK); cusp and commutators non-relativistic, the relativistic coalescence not imposed, no two-component or 4c F12; validation/f12/ar_sfx2c_mp2f12.json
- tests: test_f12
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### CCSD(T)+F12 in the decoupled (additive) approximation, (T*) scaling

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvtz-f12 --frozen-core auto --correlation ccsd(t)-f12`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/f12.py, src/catrina/f12_open.py
- dependencies: pyscf
- restrictions: Ne frozen 1s, valence correlation against CCSD(T)/cc-pV(5,6)Z = -0.322537 Eh (PySCF): cc-pVDZ-F12 +5.7 mEh, cc-pVTZ-F12 -2.8 mEh, cc-pVQZ-F12 -3.5 mEh (plain CCSD(T)/QZ-F12 +14.6, CCSD(T)/cc-pV5Z +10.9); MP2-F12/QZ-F12 equals the MP2/cc-pV(5,6)Z limit to 0.2 mEh, so the 3 mEh overshoot is the bias of the additive scheme; closed shell, nonrelativistic
- tests: test_f12
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CCSD(T)-F12a and CCSD(T)-F12b (geminal coupled to the CC doubles residual)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz-f12 --frozen-core auto --correlation ccsd(t)-f12b`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/f12.py, src/catrina/f12_open.py
- dependencies: pyscf
- restrictions: doubles residual + (V + C) T (Eq. 31, V with 1 - |rs><rs|), Hylleraas-type energy with the coupled CCSD amplitudes (Eq. 41), F12b: + Eq. 42 (checked term by term), (T*) scaling; H2O/aug-cc-pVDZ valence CCSD-F12, gamma 1.5: F12a -293.46, F12b -287.01 mEh against -293.22, -287.27 in Table I of Knizia et al. (their geometry, RI basis and Gaussian geminal differ); F12 corrections to the singles residual (Eq. 38) not included; closed shell, nonrelativistic
- tests: test_f12
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Open-shell and relativistic CCSD-F12

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: CCSD(T)-F12a/b are closed-shell and nonrelativistic here
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### CASPT2 (internally contracted)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation caspt2 --cas 2,2`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/caspt2.py, src/catrina/mcscf2c.py
- dependencies: numba, pyscf
- restrictions: -
- tests: test_caspt2
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### NEVPT2 (strongly contracted)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation nevpt2 --cas 2,2`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/mcscf2c.py, src/catrina/nevpt2.py
- dependencies: pyscf
- restrictions: -
- tests: test_mcscf2c
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MS-CASPT2 and XMS-CASPT2 on SCF or SA-CASSCF orbitals (SS-SR contraction, level shift)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --point-nucleus --correlation xms-caspt2 --cas 2,2 --corr-roots 2 --pt2-orbitals sa-casscf`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/caspt2.py, src/catrina/mcscf2c.py
- dependencies: numba, pyscf
- restrictions: LiH/cc-pVDZ SA-CASSCF(2,2), 2 singlets: MS (state-specific Fock) and XMS = OpenMolcas 23.10 to 5e-7 Eh (IPEA 0); spin-pure model states selected by <S^2>; one state = IC-CASPT2 (1e-10)
- tests: test_ms_caspt2
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### QD-NEVPT2 and PC-NEVPT2 (fully internally contracted, Dyall H0)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis 6-31g --point-nucleus --correlation qd-nevpt2 --cas 2,2 --corr-roots 2 --pt2-orbitals sa-casscf`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/caspt2.py, src/catrina/mcscf2c.py
- dependencies: numba, pyscf
- restrictions: = Prism (Sokolov group) to 1e-8 (LiH, 2 states) and 2e-8 Eh (water/6-31G CAS(4,4), 3 states), effective Hamiltonian and its diagonal; determinant formulation: 5 min for 1.1e5 determinants (Prism: seconds)
- tests: test_ms_caspt2
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MS-MR contraction, extended MS-CASPT2 with rotated Fock (RMS), QD-SC-NEVPT2

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### CIS

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis def2-svp --excited 5 --tda`
- code: src/catrina/scf_cli.py, src/catrina/excited.py, src/catrina/scf_native.py, src/catrina/tddft.py, src/catrina/response.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_tddft, test_response
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CISD, CISD+Q (Davidson)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation cisd+q`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Truncated CI of any level: CID, CISDT, CISDTQ, CISDTQP

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods ci mol.xyz --basis sto-3g --ci-level cisdtq --frozen-core`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: CISD = PySCF CISD to 1e-9 Eh; CISD > CISDT > CISDTQ > FCI; Be CISDTQ = FCI
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### FCI

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation fci`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py, src/catrina/mcscf2c.py, src/catrina/selected_ci.py
- dependencies: numba, pyscf
- restrictions: spinor FCI (own); scalar route through PySCF
- tests: test_manybody, test_selected_ci
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Heat-bath selected CI + PT2

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation hci`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/mcscf2c.py, src/catrina/selected_ci.py, src/catrina/engine/correlated.py
- dependencies: numba, pyscf
- restrictions: -
- tests: test_selected_ci
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CIPSI (selection by the second-order energy, extrapolation to E_PT2 = 0)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation cipsi --cipsi-pt2 1e-5`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/methods_extra.py, src/catrina/dmet.py
- dependencies: pyscf
- restrictions: E_var + E_PT2 = FCI within 5e-8 Eh (LiH/6-31G, stretched N2/STO-3G, H2: exact); any spinor Hamiltonian
- tests: test_advanced_correlation
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### ASCI and stochastic selected CI

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: CIPSI and HCI cover deterministic selection
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### CASCI, CASSCF, RASSCF, GASSCF

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation casscf --cas 2,2`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/mcscf2c.py, src/catrina/nevpt2.py
- dependencies: pyscf
- restrictions: own 2c/4c GAS; scalar route through PySCF mcscf
- tests: test_mcscf2c
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MRCISD (uncontracted)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation mrcisd --cas 2,2`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py
- dependencies: pyscf
- restrictions: -
- tests: test_integration_ladder
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Internally contracted MRCI

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### CCD, CCSD

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/engine/ccsd.py, src/catrina/integrals_lowrank.py, src/catrina/engine/ccsd_factorized.py, src/catrina/engine/correlated.py
- dependencies: jax, pyscf
- restrictions: own spinor CCSD; scalar route through PySCF
- tests: test_ccsd, test_ccsd_factorized
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CCSD(T)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd(t)`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/correlated_properties.py, src/catrina/programs.py
- dependencies: pyscf
- restrictions: -
- tests: test_triples_memory, test_correlated_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CCSDT, CCSDT(Q), CCSDTQ (general order)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsdt`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/engine/cc_general.py, src/catrina/mcscf2c.py
- dependencies: numba, pyscf
- restrictions: determinant-based general-order CC
- tests: test_cc_general
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CCSDTQP

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### QCISD, QCISD(T)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation qcisd(t)`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Brueckner CCD, BCCD(T)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation bccd(t)`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py
- dependencies: pyscf
- restrictions: PySCF's Brueckner iterations; two electrons: BCCD = FCI to 5e-10 Eh and (T) = 0; water: singles vanish, BCCD(T) within 1 mEh of CCSD(T)
- tests: test_bccd
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Coupled-pair: LCCD, LCCSD (CEPA(0)), CEPA(1), CEPA(3), ACPF, AQCC

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation aqcc`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: -
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### EOM-EE-CCSD (energies, transition moments)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/correlated_properties.py
- dependencies: -
- restrictions: catrina.correlated_properties.eom_ccsd_spectrum
- tests: test_eom_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### EOM-IP/EA-CCSD, Fock-space (0,1)/(1,0)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/correlated_properties.py, src/catrina/engine/eom_properties.py
- dependencies: -
- restrictions: -
- tests: test_eom_ip_ea
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### EOM-CCSDT

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Orbital-optimized MP2 (OMP2)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods omp2 mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/oomp2.py
- dependencies: pyscf
- restrictions: exact analytic orbital gradient (= finite differences to 1e-9); MP2 at the HF orbitals; E(OMP2) < E(MP2); same minimum from two starts; closed shells by DF-OMP2 (Bozkaya 2014): = spin-orbital OMP2 up to the DF error (1e-6 Eh after removing it), gradient = finite differences to 1e-8, benzene/cc-pVDZ in 13 s
- tests: test_oomp2
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Pair CC (pCCD/AP1roG) and DOCI

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods pccd mol.xyz --check`
- code: src/catrina/methods_extra.py, src/catrina/pccd.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: DOCI = seniority-zero-masked FCI to 1e-13 Eh; pCCD = DOCI for H2 and within 0.3 mEh for H2O/6-31G; canonical RHF orbitals (no orbital optimization)
- tests: test_pccd
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Orbital-optimized CC, tailored CC

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Local natural orbital CCSD(T) (LNO-CCSD(T))

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis 6-31g --frozen-core auto --correlation lno-ccsd(t) --lno-thresh 1e-5`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/methods_extra.py, src/catrina/dmet.py
- dependencies: pyscf
- restrictions: pyscf-forge (optional; no Windows wheel, built from source elsewhere); vanishing threshold = canonical DF-CCSD(T) to 1e-6; the error shrinks monotonically with the threshold; closed-shell rhf only
- tests: test_advanced_correlation
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### PNO-LMP2 (pair natural orbitals, Delta E_PNO, pair prescreening)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --frozen-core auto --correlation pno-mp2 --pno-thresh 1e-8`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/pno.py
- dependencies: pyscf
- restrictions: T_CutPNO -> 0 = canonical MP2 to 5e-12 Eh; water dimer/cc-pVDZ: 4e-6 Eh at 1e-8 (18 of 38 virtuals per pair); PNOs built in the full virtual space (no PAO domains): not linear scaling
- tests: test_pno
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### DLPNO-CCSD(T) (domain-based) and open-shell local CC

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: LNO-CCSD(T) (closed shell) and PNO-LMP2 are the local methods CATRINA has; DLPNO through catrina-external (ORCA)
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Frozen natural orbitals / spinors

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd(t) --fno 1e-4`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/currents.py, src/catrina/engine/ccsd_factorized.py, src/catrina/integrals_lowrank.py, src/catrina/plot_studio.py, src/catrina/capabilities.py, src/catrina/examples.py, src/catrina/iqa.py, src/catrina/electronic_state.py, src/catrina/integral_store.py, src/catrina/field_images.py, src/catrina/dkh.py, src/catrina/scf_dirac.py
- dependencies: numba, pyscf
- restrictions: -
- tests: test_audit_fixes
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Multireference coupled cluster

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### DMRG (MPS/MPO)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation dmrg --cas 6,6 --dmrg-bond-dim 200`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py
- dependencies: block2, pyscf
- restrictions: block2, installed only when available on the platform; N2 CAS(6,6), M = 200: DMRG = exact CASCI to 3e-13 Eh; multireference cases beyond exact-CASCI size not yet benchmarked
- tests: test_cas_starts_dmrg
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### THC-CCSD: least-squares tensor hypercontraction of the particle-particle ladder (nonrelativistic and X2C spinors)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods thc-ccsd h2o.xyz --basis cc-pvdz --frozen-core --check`
- code: src/catrina/methods_extra.py, src/catrina/thc.py, src/catrina/engine/ccsd_factorized.py
- dependencies: pyscf
- restrictions: against the CCSD with the ladder from the same DF vectors: water/cc-pVDZ 150 points 1.5e-6 Eh, 200 points 4e-16 (full rank); water/aug-cc-pVDZ 150/250/350 points 1.2e-3/1.0e-4/8e-6 Eh, default threshold 1e-11; HBr/cc-pVDZ X2C-1e spinors (complex): 150 points 2e-8, 250 points 3e-12, imaginary part < 1e-13; only the O(o^2 v^4) ladder is hypercontracted, the other blocks come from DF vectors (O(o v^3) memory); Python implementation, slower than PySCF's CCSD for small molecules
- tests: test_thc
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Tree tensor networks, PEPS; THC of all CCSD blocks (THC-CCSD with O(N^4) scaling)

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### DMET, one-shot and self-consistent (FCI impurity solver)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods dmet h8.xyz --basis sto-3g --dmet-fragments size:2 --dmet-self-consistent`
- code: src/catrina/methods_extra.py, src/catrina/scf_cli.py, src/catrina/dmet.py
- dependencies: pyscf
- restrictions: one fragment = FCI to 1e-9; H8/STO-3G with 2-atom fragments: one-shot 8.8/12.2/5.4 mEh from FCI, self-consistent -2.9/-5.3/-2.0 mEh at 1.0/1.5/2.0 A (fragment densities matched to 1e-5); closed shell
- tests: test_advanced_correlation
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Local active space (LAS) and DMET with CC/DMRG solvers

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Automatic active-space selection

- status / evidence: **partial / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation casscf --cas 4,4 --cas-guess auto`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py
- dependencies: pyscf
- restrictions: the size is given; the start (SCF and MP2/UHF natural orbitals, lowest kept) reaches the global CASSCF minimum found by PySCF from random starts (water/STO-3G (4,4), several stationary points); no entanglement-based selection of the orbitals
- tests: test_cas_starts_dmrg
- benchmark: none
- measured: validation not run; smoke not run
- repair: the missing part (see the restrictions) is not implemented

### Phaseless AFQMC (RHF/UHF trial) with blocking error bars

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-methods afqmc lih.xyz --basis sto-3g --afqmc-blocks 100`
- code: src/catrina/methods_extra.py, src/catrina/scf_cli.py, src/catrina/dmet.py
- dependencies: pyscf
- restrictions: ipie (optional); LiH/STO-3G within the statistical error of FCI; water/6-31G 2-4 mEh below FCI at dt = 0.002-0.005 (phaseless and timestep bias, reported, not corrected); no multideterminant trial
- tests: test_advanced_correlation
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Initiator FCIQMC (integer walkers, shift and projected energy)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods fciqmc mol.xyz --basis sto-3g --fciqmc-initiator 0`
- code: src/catrina/methods_extra.py, src/catrina/fciqmc.py, src/catrina/dmc.py
- dependencies: numba, pyscf
- restrictions: every H element = PySCF FCI to 1e-12; water/STO-3G, n_add 0: FCI within the error bar (3 seeds, 4e-5 Eh); water/6-31G frozen core, n_add 3, 57k walkers: -0.10 +- 0.08 mEh from FCI; dense walker store (<= 1.5e8 dets)
- tests: test_qmc
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### VMC and fixed-node DMC (Slater-Jastrow, tau -> 0)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods dmc he.xyz --basis cc-pvtz`
- code: src/catrina/methods_extra.py, src/catrina/fciqmc.py, src/catrina/dmc.py
- dependencies: numba, pyscf
- restrictions: nodeless: He -2.90283(69) vs exact -2.903724, H2 -1.17347(87) vs -1.174476; Be (HF nodes) -14.6522(29) vs fixed-node literature -14.657; all-electron moves (large timestep error, extrapolated); no pseudopotentials, no multideterminant trial, no wave-function optimization beyond a variance grid
- tests: test_qmc
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RMC, stochastic CC, multideterminant and backflow QMC

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: QMCPACK (NCSA open source) and CHAMP are open-source references
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Orbital-optimized DOCI (seniority-zero geminals, Newton orbital steps)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods oo-doci h2.xyz --basis 6-31g`
- code: src/catrina/methods_extra.py, src/catrina/geminals.py
- dependencies: pyscf
- restrictions: two electrons: = FCI (PySCF) to 1e-11 Eh (H2, cc-pVDZ and 6-31G**); analytic orbital gradient = finite differences of the energy; the Newton step uses a finite-difference Hessian (cost grows as the square of the number of orbital rotations: small molecules); closed shells, nonrelativistic; no OO-pCCD (DOCI is the variational counterpart)
- tests: test_geminals
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

## Relativity: Hamiltonians, nuclei, QED, picture change

### Kramers-paired spinor geminals: two-component (X2C-1e) spinor DOCI with spin-orbit coupling

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods spinor-doci he.xyz --basis cc-pvdz --optimize-orbitals`
- code: src/catrina/methods_extra.py, src/catrina/geminals.py
- dependencies: pyscf
- restrictions: two electrons in the natural spinors: = exact two-component FCI to 1e-13 Eh (He, Ne8+); nonrelativistic Hamiltonian: = spatial DOCI to 1e-14 Eh (H6, three pairs); Kramers-restricted orbital optimization (--optimize-orbitals: BFGS on the generators [[A, B], [-B*, A*]], analytic gradient = finite differences): He = 2c FCI to 1e-9 Eh, LiH/6-31G = spatial OO-DOCI on spin-free X2C to 2.4e-9 Eh; no four-component geminals, no relativistic F12
- tests: test_geminals
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

## Electron correlation

### Geminals beyond AP1roG (AGP, APSG); NOFT; density-matrix functionals

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: AP1roG/pCCD and DOCI are in catrina-methods pccd; OO-DOCI and Kramers-paired spinor DOCI in oo-doci and spinor-doci
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Multiconfiguration pair-density functional theory (MC-PDFT)

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods mcpdft mol.xyz --cas 2,2`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: H2 at 6 A: tPBE/CAS(2,2) = 2 E(H, PBE) within 5 mEh where restricted PBE fails
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Direct RPA correlation energy

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods rpa mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: PySCF (density fitting, frequency integration) = CATRINA's plasmon formula with exact integrals to 2e-4 Eh
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### G0W0 and evGW quasiparticle energies

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods gw mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: water: the GW IE is closer to the experimental 12.62 eV than Koopmans
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Fully self-consistent and quasiparticle self-consistent GW (scGW, qsGW)

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### GW-BSE excitations (BSE@G0W0)

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods bse mol.xyz`
- code: src/catrina/methods_extra.py
- dependencies: pyscf
- restrictions: exact limit: with W = v and HF energies PySCF's BSE solver = DF-TDHF to 1e-8 eV; the task crashed on the PySCF 2.15 API before (found by its first test); no comparison with a published BSE benchmark yet; no self-consistent GW
- tests: test_gw_bse
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### ADC(2), ADC(2)-X, ADC(3): IP, EA, EE, CVS-IP

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods adc mol.xyz --type ip`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: water: ADC(2) < EOM-IP-CCSD < ADC(3), the known bracketing
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### AGF2 (auxiliary second-order Green's function)

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods agf2 mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: IP within 0.5 eV of EOM-IP-CCSD
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Particle-particle RPA (correlation, double ionization/addition, excitations from N-2)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods pprpa mol.xyz --check`
- code: src/catrina/methods_extra.py, src/catrina/pprpa.py
- dependencies: pyscf
- restrictions: E_c = ladder CCD (solved independently) to 1e-10 Eh for H2O and N2; two electrons from the bare nuclei = FCI; large closed shells through PySCF's spin-adapted DF pp-RPA, = CATRINA's exact route to 2e-6 Eh
- tests: test_pprpa
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RPA + SOSEX (ring CCD)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods sosex mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/sosex.py
- dependencies: pyscf
- restrictions: ring-CCD dRPA = plasmon formula to 1e-12; RPA+SOSEX = 0 for the H atom; second-order limit = MP2
- tests: test_sosex
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Second Born self-energy (GF2) beyond AGF2

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: AGF2 (catrina-methods agf2) is available
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Dynamical mean-field theory

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Static/dynamic correlation diagnostics (T1, D1, D2, NOON)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/manybody.py, src/catrina/engine/correlated.py
- dependencies: pyscf
- restrictions: catrina.correlation_diagnostics
- tests: test_manybody
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Relativistic correlation (2c, 4c no-pair)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf h2.xyz --method dhf --basis cc-pvdz --correlation ccsd(t)`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/engine/ccsd.py, src/catrina/mcscf2c.py, src/catrina/nevpt2.py
- dependencies: jax, pyscf
- restrictions: method x Hamiltonian matrix (tools/correlation_matrix.py): 33 methods on rhf/uhf (nr, sfX2C, DKH2, ZORA), ghf (X2C, ZORA-SO) and 4c DHF; every method that is exact for two electrons equals FCI within 1e-9 Eh in all 125 such cells; the matrix is the generated table of the manual
- tests: test_ccsd, test_mcscf2c, test_correlation_matrix
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

## Relativity: Hamiltonians, nuclei, QED, picture change

### Nonrelativistic Schroedinger

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --hamiltonian nr`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### First-order Pauli corrections (mass-velocity, Darwin)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --pauli`
- code: src/catrina/scf_cli.py, src/catrina/nuclear.py, src/catrina/zora_pauli.py, src/catrina/validation_radial_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_zora_pauli
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Breit-Pauli spin-orbit mean field (SOMF, perturbative)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods finestructure cl.xyz --basis unc-cc-pvtz`
- code: src/catrina/methods_extra.py, src/catrina/soc.py
- dependencies: pyscf
- restrictions: H 2p zeta = alpha^2/48 within 1 %; = PyBlock2's assembly to 1e-12; 2P splittings B 14.3, F 409, Cl 843 cm-1 (exp. 15.3, 404, 882); Al 93 (exp. 112)
- tests: test_soc
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Douglas-Kroll-Hess DKH1-DKH5 (scalar)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --hamiltonian dkh2`
- code: src/catrina/scf_cli.py, src/catrina/dkh.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/validation_radial_dirac.py, src/catrina/nuclear_qed.py, src/catrina/nuclear.py, src/catrina/electronic_state.py, src/catrina/geometry.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_dkh_orders, test_hamiltonians
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### ZORA scalar and spin-orbit

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method ghf --hamiltonian zora-so`
- code: src/catrina/scf_cli.py, src/catrina/nuclear.py, src/catrina/zora_pauli.py, src/catrina/validation_radial_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_zora_pauli
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Spin-free X2C-1e

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --hamiltonian sfx2c1e`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### X2C-1e with spin-orbit

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method ghf --hamiltonian x2c1e`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/properties.py, src/catrina/zora_pauli.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native, test_picture_change
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### amfX2C and eamfX2C: two-electron scalar and spin-orbit picture-change corrections from atomic 4c densities

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods amfx2c ar.xyz --basis cc-pvdz --check`
- code: src/catrina/methods_extra.py, src/catrina/amfx2c.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: Ar/cc-pVDZ: E - E(4c DHF) = -6.8e-5 Eh and occupied spinor energies within 1.9e-5 Eh (X2C-1e: +5.0e-2 and 3.7e-2); Kr: -1.8e-3 / 3.7e-4 (X2C-1e 0.48 / 0.33); HBr/unc-cc-pVDZ against CATRINA's own 4c DHF: -1.3e-3 Eh / 1.9e-4 Eh (X2C-1e 0.44 / 0.30); spinor MP2/CISD/CCSD/CCSD(T) on the corrected Hamiltonian (--amf-correlation): Ar MP2 within 8e-5 Eh of CATRINA's 4c no-pair MP2 (X2C-1e 0.05); in catrina-scf's own GHF (--hamiltonian x2c1e --amfx2c eamf): Ar SCF equal to the standalone route within 1e-7 Eh and spinor MP2 -528.814456796 Eh in both; property routes not yet
- tests: test_amfx2c
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Screened-nucleus spin-orbit (SNSO)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method ghf --hamiltonian x2c1e-snso`
- code: src/catrina/scf_cli.py, src/catrina/decomposition.py, src/catrina/electronic_state.py, src/catrina/correlated_properties.py
- dependencies: pyscf
- restrictions: -
- tests: test_decomposition
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### BSS, IOTC

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: X2C is the exact-decoupling formulation CATRINA uses
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Dirac-Coulomb

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --basis dyall-v2z`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Dirac-Coulomb-Gaunt

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dhf --basis dyall-v2z --interaction gaunt`
- code: src/catrina/scf_cli.py, src/catrina/dkh.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/validation_radial_dirac.py, src/catrina/nuclear_qed.py, src/catrina/nuclear.py, src/catrina/electronic_state.py, src/catrina/geometry.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_hamiltonians
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Dirac-Coulomb-Breit

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dhf --basis dyall-v2z --interaction breit`
- code: src/catrina/scf_cli.py, src/catrina/dkh.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/validation_radial_dirac.py, src/catrina/nuclear_qed.py, src/catrina/nuclear.py, src/catrina/electronic_state.py, src/catrina/geometry.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_hamiltonians
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Frequency-dependent (retarded) Breit

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Effective QED: Uehling, Flambaum-Ginges self-energy, Wichmann-Kroll

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --basis dyall-v2z --qed`
- code: src/catrina/scf_cli.py
- dependencies: pyscf
- restrictions: -
- tests: test_qed
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Finite nucleus: Gaussian and Fermi

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --nucleus fermi`
- code: src/catrina/scf_cli.py, src/catrina/nuclear.py
- dependencies: pyscf
- restrictions: -
- tests: test_nuclear
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Nuclear recoil (normal and specific mass shifts)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --recoil`
- code: src/catrina/scf_cli.py, src/catrina/recoil.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_recoil
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Nuclear polarization

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Picture-change corrections of operators and densities

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/properties.py, src/catrina/scf_native.py, src/catrina/zora_pauli.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_picture_change
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Superheavy elements Z = 119-172

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf`
- code: src/catrina/scf_cli.py, src/catrina/basis_registry.py, src/catrina/nuclear.py, src/catrina/validation_radial_dirac.py, src/catrina/engine/core.py
- dependencies: basis_set_exchange, pyscf
- restrictions: -
- tests: test_superheavy_dirac
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Factorial decomposition of relativistic effects (SR, SO1, SO2, 4c, Gaunt, Breit)

- status / evidence: **native / E2** (internal consistency)
- command: none
- code: src/catrina/decomposition.py, src/catrina/electronic_state.py, src/catrina/correlated_properties.py
- dependencies: pyscf
- restrictions: closure: the steps add up to P(DCB) - P(NR) exactly
- tests: test_decomposition
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Spin-orbit in correlated and excited states

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method ghf --hamiltonian x2c1e --excited 5`
- code: src/catrina/scf_cli.py, src/catrina/excited.py, src/catrina/response.py, src/catrina/scf_native.py, src/catrina/mcscf2c.py, src/catrina/nevpt2.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_response, test_mcscf2c
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Spin-orbit in NMR shielding (four-component DHF, all orders)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf hf.xyz --method dhf --basis cc-pvdz --nmr`
- code: src/catrina/scf_cli.py, src/catrina/nmr4c.py, src/catrina/currents.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.prop
- restrictions: see 'Relativistic NMR shielding': spin-orbit is part of the 4c Hamiltonian (DHF and DKS); X2C-1e spin-orbit NMR by finite fields; ZORA spin-orbit NMR absent | --nmr: accepted: rhf, uhf, rks, uks, dhf, dks with nr, dc; GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS (restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c
- tests: test_nmr4c
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Interfaces to DIRAC and ReSpect

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: candidate for independent comparisons; ORCA/Gaussian are reachable through catrina-external
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

## Basis sets and basis-set convergence

### Gaussian bases of the Basis Set Exchange (Pople, cc, def2, ANO, Dyall, x2c, -DK), offline

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvtz`
- code: src/catrina/scf_cli.py, src/catrina/basis_registry.py
- dependencies: basis_set_exchange, pyscf
- restrictions: -
- tests: test_basis_registry
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Decontracted bases, kinetic balance (RKB) of contracted bases

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dhf --basis dyall-v2z --dhf-kinetic-balance uncontract`
- code: src/catrina/scf_cli.py
- dependencies: pyscf
- restrictions: -
- tests: test_dirac_kinetic_balance
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### User bases (ORCA newgto, NWChem, Gaussian files)

- status / evidence: **native / E2** (internal consistency)
- command: none
- code: src/catrina/inputfile.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/scf_native.py, src/catrina/checkpoint.py, src/catrina/programs.py, src/catrina/jobs.py
- dependencies: basis_set_exchange, cupy, gpu4pyscf, pyscf, rdkit, yaml
- restrictions: -
- tests: test_inputfile
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### GIAO (London orbitals)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --nmr`
- code: src/catrina/scf_cli.py, src/catrina/nmr.py, src/catrina/scf_native.py, src/catrina/currents.py, src/catrina/fieldops.py, src/catrina/currents_rel.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.prop
- restrictions: --nmr: accepted: rhf, uhf, rks, uks, dhf, dks with nr, dc; GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS (restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c
- tests: test_nmr, test_currents
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Auxiliary bases for RI/DF

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --eri df`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: PySCF auxiliary-basis generator; own DF tensors
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Complete-basis-set extrapolation (X^-3, power, Karton-Martin, Feller)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-cbs mol.xyz --family cc-pV{X}Z --cardinals 3,4`
- code: src/catrina/cbs.py, src/catrina/counterpoise.py
- dependencies: pyscf
- restrictions: He full CI: the exact correlation energy recovered to 0.03 mEh
- tests: test_cbs_counterpoise
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Counterpoise correction of BSSE (Boys-Bernardi)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-cp dimer.xyz --fragments 1-3,4-6 --basis aug-cc-pvdz`
- code: src/catrina/counterpoise.py, src/catrina/cbs.py
- dependencies: pyscf
- restrictions: rhf/uhf/rks/uks, nr or sfx2c1e, MP2/CCSD/CCSD(T) with frozen core (PySCF); BSSE > 0 and vanishing with the basis checked
- tests: test_cbs_counterpoise
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Slater-type orbitals, numerical atomic orbitals

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Plane waves, wavelets, finite elements, real-space grids

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: belong to periodic codes (Quantum ESPRESSO, CP2K) and multiresolution codes (MADNESS)
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Explicitly correlated (F12) bases

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --basis cc-pvtz-f12 --correlation mp2-f12`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/f12.py, src/catrina/f12_open.py
- dependencies: pyscf
- restrictions: cc-pVXZ-F12 with their OptRI sets (Yousaf & Peterson 2008) for the CABS
- tests: test_f12
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

## Spectroscopy and magnetic response

### IR: harmonic frequencies, normal modes, intensities

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --frequencies`
- code: src/catrina/scf_cli.py, src/catrina/geometry.py, src/catrina/dkh.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/validation_radial_dirac.py, src/catrina/nuclear_qed.py, src/catrina/nuclear.py, src/catrina/electronic_state.py, src/catrina/ts.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: finite differences at any level
- tests: test_hamiltonians, test_ts
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Raman activities

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --frequencies --raman`
- code: src/catrina/scf_cli.py, src/catrina/geometry.py, src/catrina/electronic_state.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### UV-Vis: TDHF/TDDFT (RPA, TDA), singlets/triplets, spin-orbit

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rks --xc pbe0 --excited 10`
- code: src/catrina/scf_cli.py, src/catrina/excited.py, src/catrina/scf_native.py, src/catrina/tddft.py, src/catrina/response.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_tddft, test_response
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Fluorescence (excited-state minimum, emission, Stokes shift, radiative rate); T1 emission energy

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods emission mol.xyz --method rks --xc pbe0`
- code: src/catrina/methods_extra.py, src/catrina/excited.py
- dependencies: pyscf
- restrictions: analytic TDDFT/TDA gradients = finite differences to 1e-6; w_em <= w_ad <= w_abs; Einstein A of H 2p->1s = NIST
- tests: test_excited
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Phosphorescence rates (SOMF couplings, TDA states, first-order perturbation; SO-CIS check)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods phosphorescence mol.xyz --method rks --xc pbe0`
- code: src/catrina/methods_extra.py, src/catrina/soc.py
- dependencies: pyscf
- restrictions: both paths checked against exact spin-orbit CIS in spin-orbital determinants (H2CO 119.2 vs 119.0 s-1, H2CS 1579 vs 1569 s-1); Mg 3P1 -> 1S0: 121 s-1 (PBE0 TDA) against ~220 s-1 measured; vibronic (Herzberg-Teller) intensity, which dominates many organic emitters, is not included
- tests: test_soc
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### NMR shielding (GIAO), NICS

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --nmr`
- code: src/catrina/scf_cli.py, src/catrina/nmr.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.prop
- restrictions: nonrelativistic closed shell | --nmr: accepted: rhf, uhf, rks, uks, dhf, dks with nr, dc; GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS (restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c
- tests: test_nmr
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Orbital NMR shielding of open shells (UHF/UKS, GIAO)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method uhf --multiplicity 2 --nmr`
- code: src/catrina/scf_cli.py, src/catrina/nmr.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.prop
- restrictions: = PySCF UHF/UKS NMR (NH2, after correcting its response for n_alpha != n_beta) to 1e-3 ppm; closed shell as UHF = RHF (1e-8). Orbital part only: contact and pseudocontact (pNMR) shifts are absent | --nmr: accepted: rhf, uhf, rks, uks, dhf, dks with nr, dc; GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS (restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c
- tests: test_nmr_open_shell
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Frequency-dependent magnetizability (TDHF/RPA, common gauge)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods magnetizability mol.xyz --basis 6-31g* --omegas 0,0.1`
- code: src/catrina/methods_extra.py, src/catrina/magresp.py
- dependencies: pyscf
- restrictions: omega = 0 = pyscf.prop.magnetizability (common gauge) to 2e-11 au; direct solution = sum over all RPA states (1e-15); poles = TDHF excitation energies (1e-13); RHF only, no GIAO at finite frequency
- tests: test_magresp
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Paramagnetic NMR shielding (orbital + contact + pseudocontact, ZFS for S > 1/2)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method uhf --multiplicity 2 --pnmr 2`
- code: src/catrina/scf_cli.py, src/catrina/pnmr.py
- dependencies: pyscf
- restrictions: sigma = -(mu_B/g_N mu_N) g Z A equals d2F/dB dI of the spin Hamiltonian to 1e-7 (S = 1/2 ... 5/2 with ZFS); UHF/UKS: orbital GIAO + PySCF g (n_alpha != n_beta fixed) and A, ZFS spin-spin; DHF: 4c g and A of the same Kramers doublet (H atom: isotropic, pseudocontact = the missing QED g anomaly only), no 4c orbital part
- tests: test_pnmr
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### NMR spin-spin couplings

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --ssc all`
- code: src/catrina/scf_cli.py
- dependencies: pyscf, pyscf.prop
- restrictions: PySCF-properties; the Fermi-contact term = finite-field UHF second derivative (5e-5); PSO, DSO and SD only through the library | --ssc: accepted: rhf, uhf with nr; relativistic spin-spin couplings are not implemented
- tests: test_spin_spin
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Relativistic NMR shielding: four-component DHF, restricted magnetic balance, London orbitals

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf hf.xyz --method dhf --basis cc-pvdz --nmr`
- code: src/catrina/scf_cli.py, src/catrina/nmr4c.py, src/catrina/currents.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.prop
- restrictions: PySCF's RMB/GIAO response on CATRINA's DHF state (its Fock operator checked); exact Dirac one-electron shielding to 2e-5 (Z = 1, 10) and 2e-4 (Z = 50); 1/c^2 approach to the nonrelativistic GIAO tensor; translation invariance. Closed shells, Dirac-Coulomb only; DKS: see the next entry | --nmr: accepted: rhf, uhf, rks, uks, dhf, dks with nr, dc; GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS (restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c
- tests: test_nmr4c
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Four-component DKS NMR shielding (London orbitals, RMB, XC basis terms, multicollinear kernel)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf hf.xyz --method dks --xc pbe --basis 6-31g --nmr`
- code: src/catrina/scf_cli.py, src/catrina/nmr4c_dks.py, src/catrina/nmr4c.py
- dependencies: pyscf, pyscf.prop
- restrictions: DHF limit = pyscf.prop.nmr.dhf to 1e-12 ppm; LDA and PBE -> nonrelativistic GIAO RKS as 1/c^2 (HF/6-31G: 1.59 -> 0.030 -> 2.7e-4 ppm); translation invariance 1.4e-7 ppm; Ne isotropic; grid conventions of the London and magnetic-balance basis derivatives = libcint integrals to 1e-10. No independent 4c DKS program to compare with here (DIRAC, open source, is on gitlab.com, not reachable), hence E2; no range-separated hybrids | --nmr: accepted: rhf, uhf, rks, uks, dhf, dks with nr, dc; GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS (restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c
- tests: test_nmr4c_dks
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Two-component (X2C-1e) NMR shielding by finite fields with field-dependent decoupling

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-methods nmr-x2c hcl.xyz --basis 6-31g --nmr-atoms 1`
- code: src/catrina/methods_extra.py, src/catrina/nmr4c.py, src/catrina/nmr_x2c.py
- dependencies: pyscf, pyscf.prop
- restrictions: one electron = 4c and = PySCF analytic 4c to 3e-3 ppm; many electrons = 4c DHF to 0.009 (F) / 0.05 ppm (Cl) at c = 1e3, difference ~ 1/c^2; true c: 94-130 % of the 4c relativistic shift (no 2e spin-orbit); common gauge at the nucleus (no GIAO), closed shells
- tests: test_nmr_x2c
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Four-component NMR shielding with the Gaunt interaction (native UKB Dirac-Hartree-Fock, atoms)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods nmr4c-native ne.xyz --basis unc-cc-pvtz --atom 1 --gaunt`
- code: src/catrina/methods_extra.py, src/catrina/dirac_ukb.py
- dependencies: pyscf
- restrictions: native 4c DHF in a scalar basis (catrina.dirac_ukb): restricted to RKB it equals PySCF's DHF to 1e-9 Eh (Dirac-Coulomb and -Gaunt) and its analytic common-gauge RKB shielding (755.634 vs 755.632 ppm, Ne/cc-pVDZ; Gaunt +0.0501 ppm both ways); with unrestricted kinetic balance (Cartesian l+-1 small shells, which contain sigma.p chi and the common-gauge magnetic balance) Ne Dirac-Coulomb 557.79 / 557.96 ppm (unc-cc-pVDZ/TZ) against PySCF GIAO/RMB 558.13 / 558.30; Gaunt correction +0.134 / +0.147 ppm, converging (the RKB correction oscillates, +0.05 / -0.27); atoms: common gauge at the nucleus (exact for them); molecules: see the London-orbital entry below
- tests: test_dirac_ukb
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Four-component NMR shielding of molecules with London orbitals, Dirac-Coulomb and Dirac-Coulomb-Gaunt (native UKB)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods nmr4c-native hf.xyz --basis 6-31g --atom 1 --gaunt`
- code: src/catrina/methods_extra.py, src/catrina/dirac_london.py, src/catrina/dirac_ukb.py
- dependencies: pyscf
- restrictions: catrina.dirac_london: London phases on every large and small function, analytic field gradient (Pulay-type terms: r-weighted one-electron integrals from a raised Cartesian basis, exact to 2e-16; two-electron terms from libcint int2e_ig1 over the Coulomb and Gaunt classes) and moment derivative by Richardson-extrapolated central differences. RKB + London = PySCF's GIAO DHF shielding: HF/6-31G F 559.2831 / 641.7403 ppm (xx / zz), H 20.5540 / 43.2198 against 559.2831 / 641.7403 and 20.5541 / 43.2198; translating the molecule changes sigma by 1e-4 ppm (common gauge: ~100 ppm); UKB Dirac-Coulomb F 372.83 / 479.41 (PySCF GIAO/RMB 376.58 / 483.18: a different small space); Gaunt correction F -0.074 / +0.067, H -0.030 / +0.002 ppm. Closed shells; cost ~10 min per nucleus with Gaunt for HF/6-31G (two cores)
- tests: test_dirac_london
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Relativistic spin-spin couplings, Breit (retarded) NMR, correlated relativistic NMR

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: ReSpect and DIRAC are the references; Gaunt NMR of atoms and molecules (London orbitals) is native (catrina.dirac_ukb, catrina.dirac_london)
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### EPR g tensor (four-component Kramers doublets)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --multiplicity 2 --gtensor`
- code: src/catrina/scf_cli.py, src/catrina/epr.py, src/catrina/scf_dirac.py
- dependencies: pyscf
- restrictions: --gtensor: accepted: dhf, dks with dc; four-component dhf/dks Kramers doublets (spin-orbit coupling to all orders)
- tests: test_epr
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### EPR hyperfine A tensor (four-component)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --multiplicity 2 --hyperfine 1`
- code: src/catrina/scf_cli.py, src/catrina/epr.py, src/catrina/scf_dirac.py
- dependencies: pyscf, pyscf.prop
- restrictions: --hyperfine: accepted: dhf, dks, uhf, uks with dc, nr; four-component dhf/dks or nonrelativistic uhf/uks states
- tests: test_hyperfine
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Zero-field splitting (spin-spin part)

- status / evidence: **partial / E2** (internal consistency)
- command: `catrina-methods zfs mol.xyz --multiplicity 3 --method uhf`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf, pyscf.prop
- restrictions: tensor symmetric and traceless, E = 0 for linear O2; the spin-orbit part of PySCF 2.15 is broken (undefined names) and is not used
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Moessbauer: quadrupole splitting (EFG)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dhf --efg`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: isomer shift (contact density) absent
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Electronic circular dichroism (rotatory strengths, length and velocity forms)

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods ecd mol.xyz --nroots 10`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: mirror images give opposite R; length and velocity forms agree with aug-cc-pVDZ
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### VCD, ROA

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### XPS core binding energies (Delta-SCF/MOM, CVS-ADC(2))

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-methods xps mol.xyz --atom 1`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: water O 1s within 1.5 eV of 539.9 eV
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### XAS (CVS-TDA/TDDFT) and XES (core-hole ground-state-orbital model)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods xas mol.xyz --method rks --xc bhandhlyp --atom 1`
- code: src/catrina/methods_extra.py, src/catrina/xray.py
- dependencies: pyscf
- restrictions: CVS without separation = TDA to 1e-8; CVS core roots = full-TDA core roots within 0.05 eV; water XES lines within 1.5 eV of experiment; the absolute edge comes from spin-purified Delta-SCF (MOM): water O 1s -> 4a1 533.9 eV and -> 2b2 535.5 eV with B3LYP/sfX2C (exp. 534.0, 535.9); CVS-TDDFT alone is 13 eV low with PBE0
- tests: test_xray
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### PES: ionization energies (EOM-IP, delta-SCF)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/correlated_properties.py, src/catrina/engine/eom_properties.py
- dependencies: -
- restrictions: -
- tests: test_eom_ip_ea
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### EELS, THz

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Rotational constants

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --frequencies`
- code: src/catrina/scf_cli.py, src/catrina/geometry.py, src/catrina/wavefunction_io.py, src/catrina/native.py, src/catrina/structure_tools.py
- dependencies: cclib, pyscf
- restrictions: isotopic masses (the average masses used before were 0.06 % off for CO); 12C16O B_e = 1.93128 cm-1 reproduced; equilibrium constants, not vibrationally averaged B0
- tests: test_wavefunction_io
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Magnetically induced current density (GIAO), plane integrals, 2D/3D maps

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --current-density`
- code: src/catrina/scf_cli.py, src/catrina/currents.py, src/catrina/fieldops.py, src/catrina/scf_native.py, src/catrina/currents_rel.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: gauge-origin independence checked | --current-density: accepted: rhf, uhf, rks, uks, dhf, dks with nr, sfx2c1e, dkh1, dkh2, dkh3, dkh4, dkh5, dc; nonrelativistic and scalar-relativistic rhf/uhf/rks/uks states, and closed-shell four-component Dirac-Coulomb DHF and DKS (the fully relativistic current is four-component: --method dhf or dks; LDA/GGA/global hybrids); not two-component (X2C/ZORA with spin-orbit) or open-shell 4c
- tests: test_currents
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Current density of open shells (UHF) and its spin part

- status / evidence: **partial / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method uhf --current-density`
- code: src/catrina/scf_cli.py, src/catrina/currents.py, src/catrina/fieldops.py, src/catrina/scf_native.py, src/catrina/currents_rel.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: UHF current; separate spin-current maps absent | --current-density: accepted: rhf, uhf, rks, uks, dhf, dks with nr, sfx2c1e, dkh1, dkh2, dkh3, dkh4, dkh5, dc; nonrelativistic and scalar-relativistic rhf/uhf/rks/uks states, and closed-shell four-component Dirac-Coulomb DHF and DKS (the fully relativistic current is four-component: --method dhf or dks; LDA/GGA/global hybrids); not two-component (X2C/ZORA with spin-orbit) or open-shell 4c
- tests: test_currents
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Scalar-relativistic current density (sfX2C, DKH)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --hamiltonian sfx2c1e --current-density`
- code: src/catrina/scf_cli.py, src/catrina/currents.py, src/catrina/fieldops.py, src/catrina/scf_native.py, src/catrina/currents_rel.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: --current-density: accepted: rhf, uhf, rks, uks, dhf, dks with nr, sfx2c1e, dkh1, dkh2, dkh3, dkh4, dkh5, dc; nonrelativistic and scalar-relativistic rhf/uhf/rks/uks states, and closed-shell four-component Dirac-Coulomb DHF and DKS (the fully relativistic current is four-component: --method dhf or dks; LDA/GGA/global hybrids); not two-component (X2C/ZORA with spin-orbit) or open-shell 4c
- tests: test_currents
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Four-component induced current density (RMB, London spinors, spin-orbit to all orders)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf bz.xyz --method dhf --basis sto-3g --current-density --ring-current 1,2@1,2,3,4,5,6`
- code: src/catrina/scf_cli.py, src/catrina/currents.py, src/catrina/nmr4c.py, src/catrina/scf_native.py, src/catrina/nmr4c_dks.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.prop
- restrictions: j = c psi^+ alpha psi from the first-order RMB/GIAO spinors (positive and negative energy); Biot-Savart of it = the 4c shielding tensor (1e-9 at fine grids; dia and para separately with a common origin); 1/c^2 limit = CATRINA's nonrelativistic current; translation invariant; benzene/STO-3G ring current 14.240 vs 14.245 nA/T nonrelativistic. Closed-shell DHF and DKS (DKS: Biot-Savart = the DKS shielding, test_nmr4c_dks; LDA/GGA/global hybrids with the multicollinear kernel) | --current-density: accepted: rhf, uhf, rks, uks, dhf, dks with nr, sfx2c1e, dkh1, dkh2, dkh3, dkh4, dkh5, dc; nonrelativistic and scalar-relativistic rhf/uhf/rks/uks states, and closed-shell four-component Dirac-Coulomb DHF and DKS (the fully relativistic current is four-component: --method dhf or dks; LDA/GGA/global hybrids); not two-component (X2C/ZORA with spin-orbit) or open-shell 4c
- tests: test_nmr4c, test_nmr4c_dks
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Current density of excited states, frequency-dependent J(omega), two-component current

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: research frontier; GIMIC/ReSpect are the references
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

## Chemical and topological analysis

### QTAIM: critical points, bond paths, basins, properties (four-component, X2C, NR)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-engine mol.gbw`
- code: src/catrina/engine/core.py, src/catrina/aim_summary.py, src/catrina/engine_report.py, src/catrina/launchers.py, src/catrina/wfn_fields.py, src/catrina/fieldops.py, src/catrina/scf_cli.py, src/catrina/nmr.py
- dependencies: pyscf
- restrictions: AIMAll-style summary; relativistic densities
- tests: test_aim_summary, test_integration_ladder, test_wfn_fields
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### IQA (nonrelativistic)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --iqa qtaim`
- code: src/catrina/scf_cli.py, src/catrina/iqa.py
- dependencies: numba, pyscf
- restrictions: --iqa: accepted: rhf, uhf, rks, uks, dhf with nr, dc; IQA exists for nonrelativistic rhf/uhf/rks/uks states and for four-component Dirac-Coulomb DHF with point nuclei; not for X2C/DKH/ZORA (nonlocal or gauge-dependent operators), DKS, Gaunt/Breit or correlated relativistic densities
- tests: test_iqa
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Relativistic IQA: four-component Dirac-Hartree-Fock

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --iqa becke`
- code: src/catrina/scf_cli.py, src/catrina/iqa.py, src/catrina/scf_dirac.py
- dependencies: numba, pyscf
- restrictions: closure to the DHF energy within 1e-5 Eh (grid); one-electron, Coulomb and exchange sums = the SCF terms to 1e-5; c -> inf: each atom's kinetic coupling + rest mass -> its Laplacian-form kinetic energy and the pair terms -> nonrelativistic IQA to 1e-7 | --iqa: accepted: rhf, uhf, rks, uks, dhf with nr, dc; IQA exists for nonrelativistic rhf/uhf/rks/uks states and for four-component Dirac-Coulomb DHF with point nuclei; not for X2C/DKH/ZORA (nonlocal or gauge-dependent operators), DKS, Gaunt/Breit or correlated relativistic densities
- tests: test_iqa_dirac
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### IQA of X2C/DKH/ZORA and Dirac-Kohn-Sham states

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: nonlocal one-electron operators (X2C/DKH); DKS needs an xc partition of the relativistic density
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### ELF topology (attractors, basins, synaptic order)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --elf-basins`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/elf_topology.py
- dependencies: pyscf
- restrictions: -
- tests: test_elf_topology
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### LOL, NCI/RDG, IRI, IGMH, MEP

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-field cube mol_scf.molden --props lol,rdg,iri --spacing 0.3`
- code: src/catrina/fieldops.py
- dependencies: pyscf
- restrictions: -
- tests: test_density_descriptors
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Natural bond orbitals: Lewis structure, hybrids, E(2)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods nbo mol.xyz --method rks --xc b3lyp --basis 6-31g*`
- code: src/catrina/methods_extra.py, src/catrina/nbo.py
- dependencies: pyscf
- restrictions: orthonormal NBOs, occupancies sum to N; textbook Lewis structures (water 99.97 %, benzene 97.1 %); ethane anti sigma CH -> sigma* CH 2.2 and benzene pi -> pi* 20.3 kcal/mol (literature ~2.5 and ~20); NRT not included
- tests: test_nbo
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### IAO/IBO

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --ibo`
- code: src/catrina/scf_cli.py, src/catrina/orbital_analysis.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_orbital_analysis
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### AdNDP, ELI-D

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Laplacian of the density, source function, stress tensor

- status / evidence: **native / E2** (internal consistency)
- command: none
- code: src/catrina/chemical_indices.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_chemical_indices
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Delocalization, multicenter and aromaticity indices (DI, MCI, Iring, PDI, HOMA)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf benzene.xyz --method rhf --aromaticity 1,2,3,4,5,6`
- code: src/catrina/scf_cli.py, src/catrina/chemical_indices.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_chemical_indices
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-ldm h2o_catrina_v1.0.0_artifacts --superatoms 2,3`
- code: src/catrina/ldm.py
- dependencies: pyscf
- restrictions: from the LI/DI of any QTAIM state of the engine (NR, X2C, 4c DHF; correlated from the 2-RDM); closure sum_B zeta_AB = N(A) to 1e-6 e (water HF, N2 4c DHF/GCCSD/CASSCF); no independent LDM program run
- tests: test_ldm
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Charges: Mulliken, NPA, Hirshfeld, VDD, CHELPG, MSK, QTAIM

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --charges all`
- code: src/catrina/scf_cli.py, src/catrina/charges.py, src/catrina/scf_native.py, src/catrina/bonding.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_charges
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Loewdin charges (all Hamiltonians, 4c layout)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --charges lowdin`
- code: src/catrina/scf_cli.py, src/catrina/charges.py, src/catrina/scf_native.py, src/catrina/bonding.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: agrees with an independent scalar route
- tests: test_charges
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CM5 charges (Hirshfeld mapped by Charge Model 5)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rks --xc b3lyp --charges cm5`
- code: src/catrina/scf_cli.py, src/catrina/charges.py, src/catrina/scf_native.py, src/catrina/bonding.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: parameters checked against two independent implementations; charge dipoles of H2O, NH3, HF, H2CO, HCN closer to experiment than Hirshfeld's by more than a factor 2
- tests: test_charges
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Iterative Hirshfeld (Hirshfeld-I) charges

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf ... --charges hirshfeld-i`
- code: src/catrina/scf_cli.py, src/catrina/charges.py, src/catrina/scf_native.py, src/catrina/bonding.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: fixed point independent of the starting promolecule to 1e-7; closer to CHELPG than Hirshfeld for H2O and OH-; pro-atoms are spherical RHF ions in the molecular basis
- tests: test_charges
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Becke fuzzy-atom populations

- status / evidence: **partial / E2** (internal consistency)
- command: none
- code: src/catrina/chemical_indices.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: Becke cells used for indices and IQA; not a --charges scheme
- tests: test_chemical_indices
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Conceptual DFT: Fukui functions (condensed, on a grid)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rks --xc pbe0 --fukui`
- code: src/catrina/scf_cli.py
- dependencies: pyscf
- restrictions: -
- tests: test_density_descriptors
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Conceptual DFT: chemical potential, hardness, softness, electrophilicity, local softness

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rks --xc pbe0 --fukui`
- code: src/catrina/scf_cli.py, src/catrina/scf_native.py, src/catrina/bonding.py, src/catrina/charges.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: vertical I and A by delta-SCF with the same method and Hamiltonian; eta = I - A
- tests: test_charges
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Conceptual DFT: dN_max, electrodonating/electroaccepting powers, nucleofugality, electrofugality

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rks --xc pbe0 --fukui`
- code: src/catrina/scf_cli.py, src/catrina/reaction_path.py, src/catrina/reactivity.py, src/catrina/electronic_state.py, src/catrina/examples.py, src/catrina/ts.py
- dependencies: pyscf
- restrictions: identities w- - w+ = chi, dE_n - dE_e = 2 mu, omega = -mu dN_max/2 checked
- tests: test_reactivity
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Conceptual DFT: dual descriptor, philicity, relative electro/nucleophilicity, Parr functions, frontier-orbital Fukui, Koopmans variants

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --fukui`
- code: src/catrina/scf_cli.py, src/catrina/reaction_path.py, src/catrina/reactivity.py, src/catrina/electronic_state.py, src/catrina/examples.py, src/catrina/ts.py
- dependencies: pyscf
- restrictions: f+-, f0 and the Parr functions integrate to 1 and the dual descriptor to 0; carbonyl C electrophilic, O nucleophilic in all of them; Parr functions for collinear spin only
- tests: test_reactivity
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Conceptual DFT: condensed linear response function, Fukui potential

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods chi mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/reaction_path.py, src/catrina/reactivity.py, src/catrina/electronic_state.py, src/catrina/examples.py, src/catrina/ts.py
- dependencies: pyscf
- restrictions: chi symmetric to 1e-7 and rows summing to zero without imposing either, negative semidefinite; v_f+ at O = Hellmann-Feynman derivative of E(N+1)-E(N) in Z_O to 1e-7
- tests: test_reactivity
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Conceptual DFT: hardness kernel eta(r, r'), non-condensed response

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### SAPT0 (all terms: elst10, exch10 S^inf and S^2, ind20,r, exch-ind20,r, delta HF, disp20, exch-disp20)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods sapt dimer.xyz --fragment 1-3 --basis aug-cc-pvdz --frozen-core`
- code: src/catrina/methods_extra.py, src/catrina/sapt.py
- dependencies: pyscf
- restrictions: water dimer/aug-cc-pVDZ against Psi4 (DF, frozen core), mEh: elst -13.3757 (-13.3754), exch 11.2131 (11.2182), ind20 -4.5762 (-4.5753), exch-ind 2.4783 (2.4783), disp20 -3.5434 (-3.5429), exch-disp 0.6472 (0.6455), total -8.5828 (-8.5841); disp20 -> -C6/R^6 at long range
- tests: test_sapt
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### ALMO-EDA, ETS-NOCV, higher-order SAPT (SAPT2+, open-shell SAPT)

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Bond analysis of dimers (all AIMAll properties, Ehrenfest/Feynman forces)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --bond-analysis`
- code: src/catrina/scf_cli.py, src/catrina/aim_dimer.py
- dependencies: pyscf
- restrictions: -
- tests: test_aim_dimer
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

## Extended systems: crystals, surfaces, materials

### Molecules, ions, radicals, complexes, clusters

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method uhf`
- code: src/catrina/scf_cli.py, src/catrina/integrals_lowrank.py, src/catrina/scf_native.py, src/catrina/scf_dirac.py, src/catrina/molecule.py, src/catrina/native.py
- dependencies: cupy, gpu4pyscf, pyscf, rdkit
- restrictions: -
- tests: test_scf_native
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Crystals, slabs, chains (1D/2D/3D) with Gaussian orbitals and GTH pseudopotentials: HF and KS with k-point sampling

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-periodic --preset si-diamond --kmesh 3,3,3`
- code: src/catrina/periodic.py
- dependencies: ase, pyscf, pyscf.pbc
- restrictions: H2 in a box: PBE = molecule to 1e-5 Eh, HF error falls as L^-3; Si LDA indirect gap 0.50 eV, direct 2.56 eV
- tests: test_periodic
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Band structures and densities of states

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-periodic --preset si-diamond --bands --dos`
- code: src/catrina/periodic.py
- dependencies: ase, pyscf, pyscf.pbc
- restrictions: path vertices at the special points; DOS integrates to the valence electrons; Si valence width 12 eV
- tests: test_periodic
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Wannier functions, electron-phonon coupling in solids, band topology

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Periodic MP2 (k points) and DFT+U

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-periodic --preset si-diamond --method rhf --mp2`
- code: src/catrina/periodic.py
- dependencies: ase, pyscf, pyscf.pbc
- restrictions: KRHF/KMP2 on a 1x1x2 mesh = Gamma-point supercell / 2 to 1e-11; DFT+U: U = 0 is KS and dE/dU = E_U/U (Hellmann-Feynman) to 1e-9
- tests: test_periodic
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Periodic CCSD (k points)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-periodic --preset lih-rocksalt --method rhf --ccsd --basis gth-szv --kmesh 1,1,1`
- code: src/catrina/periodic.py
- dependencies: ase, pyscf, pyscf.pbc
- restrictions: KCCSD on a 1x1x2 mesh = Gamma-point CCSD of the doubled cell / 2 to 1e-10 Eh
- tests: test_periodic
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Periodic GW/BSE, periodic EOM-CC

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

## Dynamics, reactions and kinetics

### Born-Oppenheimer MD (velocity Verlet), Bussi and Berendsen thermostats

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --md 50`
- code: src/catrina/scf_cli.py, src/catrina/dynamics.py, src/catrina/geometry.py
- dependencies: pyscf
- restrictions: -
- tests: test_dynamics
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Fewest-switches surface hopping and Ehrenfest dynamics (two-state models), exact wave packets

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-qdyn tully --model 1 --k 25 --exact`
- code: src/catrina/qdynamics.py, src/catrina/ts.py
- dependencies: pyscf
- restrictions: Tully model 1 at k = 25: FSSH and Ehrenfest = exact split-operator branching within statistics
- tests: test_qdynamics
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Nonadiabatic dynamics on ab initio curves (FCI + finite-difference-overlap couplings, diatomics)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-qdyn diatomic-fssh Li,H --mass 40 --ekin 0.4`
- code: src/catrina/qdynamics.py, src/catrina/nonadiabatic.py
- dependencies: pyscf
- restrictions: LiH X/A: strictly diabatic matrix returns E1, E2, d12; exact split-operator branching 0.195 vs FSSH 0.20 and Ehrenfest 0.18 at E = 0.4 Eh; counted as the wave packet is (beyond x_split at t_end), FSSH = exact within statistics at 0.1, 0.2 and 0.4 Eh (0.118/0.130, 0.139/0.157, 0.181/0.195); EDC decoherence is too low here; real LiH mass: adiabatic (< 1e-3) both ways
- tests: test_nonadiabatic
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Multidimensional surface hopping (any dimension; EDC decoherence); on-the-fly SA-CASSCF couplings

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-qdyn lvc-fssh --trajectories 300`
- code: src/catrina/qdynamics.py, src/catrina/nonadiabatic.py
- dependencies: pyscf
- restrictions: 2D conical intersection (linear vibronic coupling): FSSH upper-state population = exact wave packet, MAE 0.036 over 1500 au with recurrences; PySCF's analytic SA-CASSCF coupling = finite-difference CI overlaps to 1 %; ensembles of on-the-fly CASSCF trajectories are costly (about a minute per step for ethylene/6-31G* on 2 cores)
- tests: test_nonadiabatic
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Car-Parrinello MD

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Path-integral MD (PILE thermostat, normal modes), centroid-virial kinetic energy

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-qdyn pimd --beads 64 --temperature 300`
- code: src/catrina/qdynamics.py, src/catrina/ts.py
- dependencies: pyscf
- restrictions: harmonic oscillator: classical limit with 1 bead, quantum <x^2> and <T> within 4 % with 64 beads; molecular potentials not yet connected
- tests: test_qdynamics
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Ring-polymer MD rates, MCTDH

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Reactivity along the reaction path: reaction force, reaction electronic flux, reaction works, profiles of mu, eta, omega, charges and Fukui functions

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-reactivity ts.json --descriptors koopmans`
- code: src/catrina/reaction_path.py, src/catrina/reactivity.py, src/catrina/electronic_state.py, src/catrina/examples.py, src/catrina/ts.py
- dependencies: pyscf
- restrictions: F against an analytic barrier (extrema at -+L atanh(1/sqrt 3)); W1 + W2 = barrier exactly; HCN -> HNC IRC
- tests: test_reactivity
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Real-time TDHF/TDDFT (fixed nuclei): kick spectra, laser pulses, time-dependent charges, populations and frontier descriptors

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-rt mol.xyz --basis sto-3g --kick 1e-4`
- code: src/catrina/rt_tddft.py
- dependencies: pyscf
- restrictions: peaks = linear-response TDHF to 2e-3 Eh with second-order convergence in dt; energy, trace, idempotency conserved; absorbed energy = promoted electrons x excitation energy; closed shell, no range-separated hybrids
- tests: test_rt_tddft
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Classical MD of rigid TIP3P water (RATTLE, NVE / stochastic velocity rescaling), g_OO(r)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-multiscale md --n-side 4`
- code: src/catrina/multiscale.py
- dependencies: ase, pyscf, rdkit
- restrictions: constraints to 1e-12 A; NVE drift < 1 meV/ps for 64 waters; <T> = 300 K; first g_OO peak 2.71 A (TIP3P 2.77)
- tests: test_multiscale
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### General force fields for organic molecules (MMFF94/94s, UFF) and their MD

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-multiscale ff CCCC --md-steps 4000`
- code: src/catrina/multiscale.py
- dependencies: ase, pyscf, rdkit
- restrictions: gradients = finite differences (an RDKit position-caching quirk found by the energy test and worked around); n-butane gauche - anti 0.78 kcal/mol; NVE drift < 0.03 kcal/mol over 4 ps; thermostat at 300 K
- tests: test_multiscale
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Biomolecular force fields (AMBER/CHARMM), PME, enhanced sampling, FEP/TI

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: OpenMM/GROMACS
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Transition-state search (P-RFO, Bofill)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-ts guess.xyz --method rhf`
- code: src/catrina/ts.py
- dependencies: pyscf
- restrictions: -
- tests: test_ts
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### NEB with climbing image (QST2/QST3)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-ts --reactant R.xyz --product P.xyz`
- code: src/catrina/ts.py
- dependencies: pyscf
- restrictions: -
- tests: test_ts
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Intrinsic reaction coordinate

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-ts guess.xyz --irc 20`
- code: src/catrina/ts.py
- dependencies: pyscf
- restrictions: -
- tests: test_ts
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Reaction networks: master equation (exact), rate equations, kinetic Monte Carlo, time scales

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-network net.yaml --kmc 200`
- code: src/catrina/network.py, src/catrina/kinetics.py
- dependencies: pyscf, yaml
- restrictions: A<->B and A->B->C equal the analytic solutions to 1e-12; 2A->B to 1e-7; KMC mean within 4 standard errors
- tests: test_network
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Canonical variational TST along the IRC (projected Hessians)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-vtst ts.json --reactant r_scf.json`
- code: src/catrina/vtst.py, src/catrina/kinetics.py, src/catrina/ts.py, src/catrina/geometry.py
- dependencies: pyscf
- restrictions: HCN <-> HNC: projected frequencies at s = 0 = saddle-point frequencies within 2 cm-1; k_GT(0) = catrina-rate TST; k_CVT <= k_TST
- tests: test_vtst
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Double-ended growing-string method with climbing node

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-gsm r.xyz p.xyz`
- code: src/catrina/gsm.py, src/catrina/ts.py, src/catrina/geometry.py
- dependencies: pyscf
- restrictions: Mueller-Brown: saddle point (-0.8220, 0.6243), E = -40.665, the intermediate minimum and second saddle on the path; molecular runs end with P-RFO and a Hessian certificate
- tests: test_gsm
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Multidimensional nuclear tunnelling along the IRC: zero- and small-curvature (ZCT, SCT)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-vtst ts.json --reactant r_scf.json --tunnelling zct,sct`
- code: src/catrina/vtst.py, src/catrina/kinetics.py, src/catrina/ts.py, src/catrina/geometry.py
- dependencies: pyscf
- restrictions: against the exact 2D quantum rate (catrina.crp) on a curved valley: ZCT 0.86 (no curvature; = 1D semiclassical error) to 0.61 (c = 0.6, 150 K) of exact, SCT 1.4-4.9 times exact for c = 0.3-0.6 (small-curvature overshoot on this model); Page-McIver curvature = geometric curvature (1e-4 model, 3 % HCN); SCT mass = Pilgrim's (test)
- tests: test_vtst
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### One-dimensional tunnelling: exact quantum kappa, uniform semiclassical kappa, ring-polymer instanton

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-tunnel eckart --barrier 10 --imag-freq 1500`
- code: src/catrina/tunnelling.py, src/catrina/kinetics.py
- dependencies: pyscf
- restrictions: exact P(E) = Poeschl-Teller analytic (1e-6); exact kappa = analytic Eckart (3e-5); semiclassical parabola = Bell (5e-4); instanton action -> WKB action; instanton kappa within 2-15 % of exact below 0.9 Tc
- tests: test_tunnelling
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RPMD below the crossover temperature (1D): mean-force centroid PMF, free-energy-maximum dividing surface, MC-started recrossing

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/rpmd.py, src/catrina/tunnelling.py, src/catrina/crp.py
- dependencies: -
- restrictions: asymmetric Eckart of Craig & Manolopoulos (natural units, 256 beads) against their published RPMD kappa: beta = 2, 4, 6, 8, 10, 12: 1.18, 1.97, 5.31, 27.5, 318, 6380 against 1.2, 2.0, 5.3, 28, 310, 6400 (the last with a +-32 % statistical error in the static factor); validation/tunnelling/rpmd_asymmetric_eckart_lowT.json. Preconditioned Crank-Nicolson moves of the internal modes (no importance weights). One dimension; the D-dimensional version is the entry RPMD in D dimensions below the crossover
- tests: test_rpmd
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RPMD rate theory (Bennett-Chandler, centroid PMF by exact free-ring-polymer sampling)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-tunnel eckart --barrier 12.55 --imag-freq 1097 --temperatures 300 --rpmd 32`
- code: src/catrina/tunnelling.py, src/catrina/rpmd.py, src/catrina/crp.py
- dependencies: pyscf
- restrictions: parabolic barrier = Bell's kappa within the sampling error (RPMD is exact there); one bead = classical; symmetric Eckart 4-21 % below the exact quantum kappa (500-200 K), as known for RPMD; D dimensions: see below
- tests: test_rpmd
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Multidimensional ring-polymer instanton (N beads, D dimensions, fluctuation prefactor)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/rpmd.py, src/catrina/tunnelling.py, src/catrina/crp.py
- dependencies: -
- restrictions: separable 2D: independent of N within 1.2 %, = 1D instanton (1 %), = exact quantum (2 %); curved valley (c = 0-0.6, 150-300 K): 1.06-1.16 times the exact 2D quantum rate. Python API on analytic potentials; on-the-fly molecular instantons are not wired
- tests: test_rpmd
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Exact 2D quantum cumulative reaction probability and thermal rate (coupled channels)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/crp.py, src/catrina/rpmd.py, src/catrina/tunnelling.py, src/catrina/vtst.py, src/catrina/lct.py
- dependencies: -
- restrictions: Numerov x sinc-DVR with exact discrete channel boundary conditions; unitarity 1e-14; separable = 1D exact x channels (2e-5); reference for SCT, instanton and RPMD (validation/tunnelling/curved_2d.json)
- tests: test_crp
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RPMD in D dimensions below the crossover (pCN chains, spline mean-force integration, free-energy-maximum plane)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/rpmd.py, src/catrina/tunnelling.py, src/catrina/crp.py
- dependencies: -
- restrictions: rpmd.rpmd_rate_nd_lowT; separable 2D valley (c = 0) against the exact separable RPMD (1D low-temperature RPMD x transverse ring-polymer partition function): 300 K, 64 beads 1.570e-15 vs 1.5525e-15 (+1.1 %); 200 K, 96 beads 9.87e-20 (61 planes) and 9.54e-20 (31 planes) vs 9.83e-20 +- 7 % (the 1D reference needed 40000 sweeps: 8.31e-20 with 12000); RPMD = 0.57 of the exact quantum rate at 200 K; trapezoid integration of the mean force gave +7 % at 300 K, hence the spline
- tests: test_rpmd
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### RPMD in D dimensions (planar centroid surface, mean-force integration, MCMC, recrossing)

- status / evidence: **native / E2** (internal consistency)
- command: none
- code: src/catrina/crp.py, src/catrina/rpmd.py, src/catrina/tunnelling.py, src/catrina/vtst.py, src/catrina/lct.py
- dependencies: -
- restrictions: static factor, separable, 300 K, 64 beads, against the exact transfer-matrix centroid density (new: catrina.rpmd.centroid_density_1d_exact): 1.0136, 1.0066, 0.9961 for three seeds; with curvature (c = 0.6) three seeds scatter by +-20 % against a reported 2 % error, hence E2; below the crossover use rpmd_rate_nd_lowT (next entry); the exact 1D reference itself is limited by double precision to rho_c/rho_free > 1e-11 (300 K here, not below the crossover); planes only, no on-the-fly molecular RPMD
- tests: test_crp
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Semiclassical transition-state theory (SCTST): VPT2 at the saddle point, Miller's multidimensional anharmonic transmission

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-methods sctst ts.xyz --method rhf --basis sto-3g`
- code: src/catrina/methods_extra.py, src/catrina/crp.py, src/catrina/sctst.py, src/catrina/tunnelling.py, src/catrina/vtst.py
- dependencies: pyscf
- restrictions: 1D Eckart: within 20 % of the exact quantum transmission from 5e-10 to 1; 2D curved valley against the exact coupled-channel rate: separable 4-11 %, c = 0.3 37 % (200 K) / 7 % (500 K), c = 0.6 factor 3.8 at 200 K (local expansion, like SCT); molecules: catrina-methods sctst at a saddle from catrina-ts (rigid-body modes projected; H3/UHF imaginary frequency = catrina-ts to 1 cm-1); no Coriolis terms; rates combine N(E) with the reactant partition function
- tests: test_sctst
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Large-curvature tunnelling (straight lines) and muOMT along the IRC

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-vtst ts_ts.json --reactant r_scf.json --tunnelling zct,sct,lct`
- code: src/catrina/vtst.py, src/catrina/crp.py, src/catrina/rpmd.py, src/catrina/tunnelling.py, src/catrina/lct.py
- dependencies: pyscf
- restrictions: ground-state straight lines between equal-V_a^G points, full potential on the line + local ZPE (energies computed along the lines: 30 x 16 per run); = ZCT for a straight path; curved 2D valley: LCT 0.08-0.46 and SCT 1.9-3.7 of the exact rate (so muOMT = SCT there); HCN -> HNC RHF/STO-3G, 300 K: ZCT 1129, SCT 2117, LCT 1374, muOMT 2233. No excited-state LCT channels (LCG4), so E2
- tests: test_crp
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Exact cumulative reaction probability with complex absorbing potentials (any 2D geometry)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/crp.py, src/catrina/crp_cap.py, src/catrina/vtst.py, src/catrina/rpmd.py, src/catrina/rpmd_collinear.py
- dependencies: -
- restrictions: catrina.crp_cap: N(E) = 4 Tr[eps_r G+ eps_p G] on a grid (8th-order finite differences, one sparse LU per energy, randomized trace), transmission-free absorbers; = the Numerov coupled-channel CRP of the curved valley to 1e-4 (0.7 % at 0.6 mEh above threshold); reaches L-shaped A + BC geometries that catrina.crp cannot
- tests: test_crp_cap
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Molecular RPMD: collinear atom-diatom reactions on an ab initio surface computed by CATRINA, with the exact quantum rate on it

- status / evidence: **native / E2** (internal consistency)
- command: none
- code: src/catrina/crp.py, src/catrina/crp_cap.py, src/catrina/vtst.py, src/catrina/rpmd.py, src/catrina/rpmd_collinear.py
- dependencies: -
- restrictions: catrina.rpmd_collinear: H + H2 on FCI/cc-pVTZ (675 points, spline within 0.002 kcal/mol of off-grid FCI; barrier 9.938 kcal/mol, 1489i cm-1); mass-scaled Jacobi coordinates; exact n-bead reactant ring polymer; RPMD against the exact CAP rate on the same surface, RPMD/exact = 0.74, 0.70, 0.62, 0.48 at 1000, 500, 300, 200 K (static-factor errors 7, 14, 4, 4 %; recrossing 0.60-0.75; validation/tunnelling/rpmd_collinear_h3.json). Found and fixed: the reactant reference used the plane-projected Hessian (2x too large K with an oblique valley). Not on-the-fly (direct dynamics would need ~1e8 electronic-structure calls); full-dimensional polyatomic RPMD absent
- tests: test_crp_cap
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### On-the-fly full-dimensional molecular RPMD (interpolated bimolecular dividing surfaces), quantum instanton

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: collinear A + BC on a grid ab initio surface exists (catrina.rpmd_collinear)
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Electron-transfer rates: Marcus, Marcus-Levich-Jortner, exact golden rule of displaced oscillators, Landau-Zener transmission and adiabaticity, McConnell superexchange

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-et rate --model mlj --coupling 10 --dG -0.4 --reorganization 0.2 --mode 1500,1.0`
- code: src/catrina/electron_transfer.py
- dependencies: pyscf
- restrictions: Marcus = classical limit of the exact golden rule (1e-12 with a classical bath); MLJ = exact golden rule within the thermal population of the quantum mode; Landau-Zener = time-dependent Schroedinger equation (1e-5); McConnell -> exact chain diagonalization; four-point reorganization from given energies only
- tests: test_electron_transfer
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Electronic couplings: two-state splitting and generalized Mulliken-Hush from SA-CASSCF/NEVPT2

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-et coupling dimer.xyz --charge 1 --basis aug-cc-pvdz`
- code: src/catrina/electron_transfer.py
- dependencies: pyscf
- restrictions: ethylene dimer cation (HAB11, MRCI+Q): 513.9/273.2/143.8/73.8 meV at 3.5/4.0/4.5/5.0 A against 519.2/270.8/137.6/68.5; GMH = exact for two-state models
- tests: test_electron_transfer
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### CDFT/FODFT couplings, PCET rates, spin-vibronic and SOC-mediated electron transfer

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: couplings come from multireference states (catrina-et coupling); no constrained DFT
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Relativistic scattering and tunnelling: one-dimensional Dirac equation, stationary (transfer matrix) and time-dependent (split operator), transmission, reflection, Klein regime

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-tunnel dirac --V0 2 --width 1 --kinetic 0.5,1.5,3`
- code: src/catrina/tunnelling.py, src/catrina/dirac_scattering.py
- dependencies: pyscf
- restrictions: c -> infinity = Schroedinger rectangular barrier (2e-5); Klein step = analytic; T + R = 1; resonances T = 1; packet propagation = stationary result (smooth barrier, 1e-5). One dimension, model potentials: no molecular or three-dimensional Dirac scattering
- tests: test_dirac_scattering
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Transition-state theory rate constants; Wigner and Eckart tunnelling

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-rate --reactant R.json --ts TS.json --product P.json`
- code: src/catrina/kinetics.py, src/catrina/thermo.py
- dependencies: pyscf
- restrictions: Eckart transmission = Schroedinger equation integrated numerically (1e-8); hbar^2 limit checked
- tests: test_kinetics_thermo
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Bond scans (dissociation curves)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --scan 1,2,0.9,3.0,12`
- code: src/catrina/scf_cli.py, src/catrina/benchmark.py, src/catrina/campaign.py, src/catrina/correlation_diagnostics.py
- dependencies: mpi4py, pyscf, yaml
- restrictions: also catrina-benchmark --dimer for Hamiltonian x method matrices
- tests: test_benchmark
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Genetic algorithm for clusters

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-ga LJ13`
- code: src/catrina/ga.py, src/catrina/dock.py
- dependencies: pyscf, rdkit
- restrictions: -
- tests: test_ga_dock
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Docking (Lamarckian GA, quantum rescoring)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-dock host.xyz lig.xyz`
- code: src/catrina/dock.py, src/catrina/ga.py
- dependencies: pyscf, rdkit
- restrictions: -
- tests: test_ga_dock
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

## Solvation, environment and multiscale

### C-PCM, COSMO, IEF-PCM, SS(V)PE

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --pcm IEF-PCM --solvent water`
- code: src/catrina/scf_cli.py, src/catrina/scf_native.py, src/catrina/solvation.py
- dependencies: cupy, gpu4pyscf, pyscf, pyscf.solvent
- restrictions: -
- tests: test_solvation
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### SMD solvation free energies

- status / evidence: **delegated / E4** (benchmark campaign: >= 10 systems with statistics against references, reproducible by a shipped tool)
- command: `catrina-methods smd mol.xyz --method rks --xc m05-2x --basis 6-31g*`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: 15 neutral solutes in water at M05-2X/6-31G* (tools/smd_validation.py): MSE -0.16, MUE 0.47 kcal/mol against the Minnesota Solvation Database; water itself is the one outlier (-8.9 vs -6.3 kcal/mol), and Q-Chem's independent SMD gives -8.75 (M06-2X/6-31G*): a property of SMD, not of the implementation
- tests: test_methods_extra
- benchmark: tools/smd_validation.py (15 systems; MSE -0.16, MUE 0.47 kcal/mol)
- measured: validation not run; smoke not run
- repair: none known (E4)

### COSMO-RS family: COSMO-SAC 2002 and COSMO-SAC-dsp activity coefficients

- status / evidence: **native / E4** (benchmark campaign: >= 10 systems with statistics against references, reproducible by a shipped tool)
- command: `catrina-methods cosmosac solute.xyz --solvent water.xyz --basis def2-tzvp`
- code: src/catrina/methods_extra.py, src/catrina/cosmosac.py
- dependencies: pyscf
- restrictions: dsp model = NIST reference values to 4e-5 in ln gamma (300 mixtures, tools/cosmosac_bell_check.py); ln gamma_inf on CATRINA's own surfaces MAE 0.66 over 9 pairs, as with the DMol3 profiles the parameters were fitted to (0.64); water in n-hexane ~6 too high with either surface (a model limit); 2002 model MAE 1.6
- tests: test_cosmosac
- benchmark: tools/cosmosac_validation.py (10 systems; ln gamma_inf MAE 1.19 (dsp, 10 pairs), 0.66 without water in n-hexane)
- measured: validation not run; smoke not run
- repair: none known (E4)

### Electrostatic embedding (point charges, QM/MM without the MM part)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --point-charges q.txt`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### ONIOM2 with hydrogen link atoms (any two PySCF levels)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-multiscale oniom solute.xyz --model 2,6 --cuts 2-1`
- code: src/catrina/multiscale.py
- dependencies: ase, pyscf, rdkit
- restrictions: equal levels = the real system to 1e-10; g-factor link geometry; ONIOM(MP2:HF) between HF and MP2
- tests: test_multiscale
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### QM/MM electrostatic embedding in TIP3P water

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-multiscale qmmm dimer.xyz --nqm 3`
- code: src/catrina/multiscale.py
- dependencies: ase, pyscf, rdkit
- restrictions: TIP3P energy = ASE to 1e-8; analytic QM gradients in the charges + LJ = finite differences to 1e-6
- tests: test_multiscale
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### QM/MM with general force fields, polarizable MM, QM/MM MD

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Frozen-density embedding

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rks --fde env.xyz`
- code: src/catrina/scf_cli.py, src/catrina/embedding.py, src/catrina/scf_native.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: --fde: accepted: rhf, uhf, rks, uks with nr, sfx2c1e, dkh1, dkh2, dkh3, dkh4, dkh5, zora, x2c1e, x2c1e-snso, zora-so; rhf/uhf/rks/uks subsystems
- tests: test_embedding
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Density matrix embedding theory (one-shot, FCI impurity solver, chemical-potential fit)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-methods dmet h6.xyz --basis sto-3g --dmet-fragments size:1`
- code: src/catrina/methods_extra.py, src/catrina/scf_cli.py, src/catrina/dmet.py
- dependencies: pyscf
- restrictions: exact limits: one fragment = FCI (1e-9), impurities spanning the molecule = FCI (1e-7); one-site H6 within 1 mEh of FCI. No correlation-potential self-consistency, closed shells, FCI solver only
- tests: test_advanced_correlation
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Polarizable embedding, Green's-function embedding

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: self-consistent DMET: see correlation
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Uniform electric field (all Hamiltonians, before decoupling)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --field 0,0,0.001`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

## Physical and chemical properties

### Dipole moment (finite field, all Hamiltonians)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method dhf --field 0,0,0.001`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Static polarizability (analytic and finite field)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --polarizability`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Static first hyperpolarizability beta

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods hyperpol mol.xyz`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf, pyscf.prop
- restrictions: analytic CPHF (PySCF) = CATRINA's finite-field second derivatives of the dipole (1e-2 au)
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Molecular electron-phonon couplings

- status / evidence: **delegated / E2** (internal consistency)
- command: `catrina-methods eph mol.xyz --check`
- code: src/catrina/methods_extra.py, src/catrina/truncated_ci.py
- dependencies: pyscf
- restrictions: analytic = finite differences; needs an optimized geometry (rotations otherwise mix in)
- tests: test_methods_extra
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Electric field gradients (NR, X2C, 4c)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method dhf --efg`
- code: src/catrina/scf_cli.py, src/catrina/electronic_state.py, src/catrina/geometry.py, src/catrina/scf_native.py, src/catrina/perturbations.py, src/catrina/properties.py
- dependencies: cupy, gpu4pyscf, pyscf
- restrictions: -
- tests: test_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Magnetizability (GIAO)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --magnetizability`
- code: src/catrina/scf_cli.py
- dependencies: pyscf, pyscf.prop
- restrictions: PySCF-properties; common-origin result = finite magnetic field (complex RHF) to 1e-5 au; the GIAO tensor is independent of the molecule's position | --magnetizability: accepted: rhf, rks with nr; PySCF's GIAO magnetizability of nonrelativistic rhf/rks states
- tests: test_magnetizability
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Orbital-relaxed correlated properties (MP2, CCSD)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/correlated_properties.py, src/catrina/correlation.py, src/catrina/programs.py
- dependencies: pyscf
- restrictions: -
- tests: test_correlated_properties
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Geometry optimization (any level)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --optimize`
- code: src/catrina/scf_cli.py, src/catrina/inputfile.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/scf_native.py, src/catrina/checkpoint.py, src/catrina/programs.py, src/catrina/jobs.py
- dependencies: basis_set_exchange, cupy, gpu4pyscf, pyscf, rdkit, yaml
- restrictions: -
- tests: test_inputfile
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Thermochemistry (ZPE, H, S, G; RRHO)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --frequencies`
- code: src/catrina/scf_cli.py, src/catrina/geometry.py, src/catrina/kinetics.py, src/catrina/thermo.py
- dependencies: pyscf
- restrictions: S(298.15 K) of H2O within 0.2 J/(mol K) of JANAF with experimental frequencies
- tests: test_kinetics_thermo
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Equilibrium constants K_p, K_c from thermochemistry

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-network --equilibrium --reactants a.json --products b.json`
- code: src/catrina/network.py, src/catrina/kinetics.py
- dependencies: pyscf, yaml
- restrictions: K = kf/kb of TST through one transition state exactly; K_c = K_p (cRT/p)^-dn
- tests: test_network
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Solubility

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Natural orbitals and occupations

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --natural-orbitals ccsd`
- code: src/catrina/scf_cli.py, src/catrina/inputfile.py, src/catrina/molecule.py, src/catrina/native.py, src/catrina/scf_native.py, src/catrina/checkpoint.py, src/catrina/programs.py, src/catrina/jobs.py
- dependencies: basis_set_exchange, cupy, gpu4pyscf, pyscf, rdkit, yaml
- restrictions: -
- tests: test_inputfile
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

## Machine learning and quantum computing

### Gaussian-process potential-energy surfaces (Matern-5/2 ARD, analytic forces)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-ml mol.xyz --method rhf --basis sto-3g`
- code: src/catrina/ml_potential.py
- dependencies: pyscf
- restrictions: water HF/STO-3G: held-out MAE 0.15-0.4 mEh with 30-40 points; forces = finite differences of the mean; one molecule's surface (descriptor not permutation-invariant)
- tests: test_ml_potential
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Neural-network potentials, neural wave functions, ML functionals

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Active learning and uncertainty quantification of GP surfaces

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-ml ...`
- code: src/catrina/ml_potential.py
- dependencies: pyscf
- restrictions: largest-sigma sampling beats random sampling at equal cost (MAE and max error); 85-97 % of held-out errors within 2 sigma
- tests: test_ml_potential
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Bayesian optimization of geometries or parameters

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: -
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Quantum computing: Jordan-Wigner qubit Hamiltonian, Pauli strings, VQE-UCCSD, phase estimation (exact state-vector simulation)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-quantum h2.xyz --vqe --qpe 10`
- code: src/catrina/quantum.py, src/catrina/methods_extra.py
- dependencies: pyscf
- restrictions: H2: 15 Pauli strings, the qubit spectrum contains PySCF's FCI, VQE = FCI to 1e-8; LiH CAS(2,4) = CASCI; no hardware noise model
- tests: test_quantum
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

## Data, interoperability, certification and benchmarks

### Wave-function files: Molden, WFX/WFN, cube, CATRINA checkpoints

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --wfx`
- code: src/catrina/scf_cli.py, src/catrina/wfn_fields.py, src/catrina/fieldops.py, src/catrina/nmr.py, src/catrina/wavefunction_io.py, src/catrina/native.py, src/catrina/structure_tools.py, src/catrina/inputfile.py, src/catrina/molecule.py, src/catrina/scf_native.py, src/catrina/checkpoint.py, src/catrina/programs.py, src/catrina/jobs.py
- dependencies: basis_set_exchange, cclib, cupy, gpu4pyscf, pyscf, rdkit, yaml
- restrictions: -
- tests: test_wfn_fields, test_wavefunction_io, test_inputfile
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Readers of ORCA .gbw and other programs' files

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-convert mol.gbw`
- code: src/catrina/convert_cli.py, src/catrina/orca_gbw.py, src/catrina/wavefunction_io.py, src/catrina/native.py, src/catrina/structure_tools.py, src/catrina/scf_cli.py
- dependencies: cclib, pyscf
- restrictions: -
- tests: test_orca_gbw, test_wavefunction_io
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### QCSchema output (AtomicResult of catrina-scf results)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-convert mol_rhf_scf.json --qcschema mol_qcschema.json`
- code: src/catrina/convert_cli.py, src/catrina/scf_cli.py, src/catrina/interop.py, src/catrina/structure_tools.py
- dependencies: pyscf
- restrictions: validated by MolSSI's qcelemental models (optional dependency); energies and nuclear repulsion carried exactly; QCSchema input (running CATRINA from an AtomicInput) is not implemented
- tests: test_interop
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### TREXIO export of any wave function CATRINA reads

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-convert mol_scf.molden --trexio mol.h5`
- code: src/catrina/convert_cli.py, src/catrina/scf_cli.py, src/catrina/interop.py, src/catrina/structure_tools.py
- dependencies: pyscf
- restrictions: written by pyscf.tools.trexio; checked by rebuilding the SCF energy from the file with the TREXIO library alone (RHF and UHF, 1e-7 Eh) and the orthonormality of the stored orbitals; TREXIO import, CI vectors and relativistic spinors are not exported
- tests: test_interop
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Per-result certificate (what was checked and what was not)

- status / evidence: **partial / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis sto-3g`
- code: src/catrina/scf_cli.py, src/catrina/currents.py, src/catrina/engine/ccsd_factorized.py, src/catrina/integrals_lowrank.py, src/catrina/plot_studio.py, src/catrina/capabilities.py, src/catrina/examples.py, src/catrina/iqa.py, src/catrina/electronic_state.py, src/catrina/integral_store.py, src/catrina/field_images.py, src/catrina/dkh.py, src/catrina/scf_dirac.py, src/catrina/log_beauty.py, src/catrina/report_html.py
- dependencies: numba, pyscf
- restrictions: the Amoxtli summary at the end of every catrina-scf .log and its HTML report: SCF energy change and gradient against the thresholds, spin contamination, imaginary frequencies, correlation diagnostics (checked); basis-set convergence, SCF stability, relativistic effects (listed as not checked, with the tool that checks them); not yet in catrina-engine and catrina-job logs
- tests: test_audit_fixes, test_log_beauty
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Memory guard and admission: orderly stop instead of a crash, suggested memory, forced runs

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation fci`
- code: src/catrina/scf_cli.py, src/catrina/correlation.py, src/catrina/memguard.py, src/catrina/inputfile.py
- dependencies: basis_set_exchange, pyscf, yaml
- restrictions: watchdog on the resident memory of the process tree and a floor on the machine's free memory, exit 75 with <program>_memory_abort.json; stages that do not fit stop with the estimate and the suggested --memory, --force-memory / ForceMemory / the interface box run them anyway; smoke run on 2 cores / 8 GB: 163 routes, none killed, peak 4.3 GB; RLIMIT_DATA only on request (it counts reserved memory and broke PySCF C routines)
- tests: test_memguard
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Reproducible validation of the atlas on an installation (catrina-validate: report per entry)

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-validate --family environment`
- code: src/catrina/validation_suite.py
- dependencies: pyscf
- restrictions: the installers ship tests/ and its data; per entry: command parses, tests ran, internal identity (E2) and independent reference (E3) passed on this computer, skips with their reason, libraries against the tested set
- tests: test_validation_suite, test_compendium
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Input cards in three spellings: ORCA-style keywords, CATRINA keywords (%options), YAML/JSON

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-job h2.cin --convert yaml`
- code: src/catrina/inputfile.py
- dependencies: basis_set_exchange, pyscf, yaml
- restrictions: the three spellings give the same commands; --convert writes one from another; the card editor of the interface completes keywords, blocks and options and marks the faulty line
- tests: test_card_syntaxes, test_input_editor_gui
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Exact one-electron Dirac and QED references

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: none
- code: src/catrina/epr.py, src/catrina/scf_dirac.py
- dependencies: pyscf
- restrictions: -
- tests: test_qed, test_epr, test_hyperfine
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### Platform check: atlas, self-test, validation, environment and a scheduler round trip in one archive

- status / evidence: **native / E2** (internal consistency)
- command: `catrina-platform-check --quick --no-self-test`
- code: src/catrina/platform_check.py
- dependencies: pyscf
- restrictions: tested on Linux with a local scheduler; Windows (.bat in the installation folder), Miztli (LSF) and Nibi (Slurm) not yet run: the archive is how those results come back
- tests: test_platform_check
- benchmark: none
- measured: validation not run; smoke not run
- repair: only internal identities: needs an independent program or published reference (E3)

### Distributed-memory (MPI) SCF of one molecule over several nodes (RHF/UHF/RKS/UKS)

- status / evidence: **delegated / E3** (independent program or published/exact reference)
- command: `catrina-mpi run mol.xyz --method rks --xc pbe0 --basis def2-svp`
- code: src/catrina/mpi_scf.py, src/catrina/methods_extra.py
- dependencies: mpi4py, pyscf
- restrictions: run under mpirun -np N; mpi4pyscf (GPL-3.0, fetched by the user with catrina-mpi fetch, never shipped); 2 processes = serial energy to 1e-9 Eh (RKS/PBE0, UHF). Its distributed CCSD hangs with PySCF 2.15 and is not offered
- tests: test_mpi_scf
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### IQA/QTAIM of one molecule distributed over MPI ranks (mpirun catrina-scf --iqa)

- status / evidence: **native / E3** (independent program or published/exact reference)
- command: `catrina-scf mol.xyz --method rhf --basis cc-pvdz --iqa qtaim`
- code: src/catrina/scf_cli.py, src/catrina/iqa.py, src/catrina/mpi_tasks.py
- dependencies: mpi4py, numba, pyscf
- restrictions: run as mpirun -np N catrina-scf ...; mpi4py (BSD-2, optional extra catrina[mpi]); gradient paths of the grid points traced in slices, Poisson solves split by basin (Coulomb) and by orbital-pair block (exchange and 2-RDM), checks split by pair, Allreduce: 2 ranks give the serial tables (water RHF/QTAIM and MP2 2-RDM/Becke, every IQA matrix to 1e-10); the pair blocks also bound the memory (ethylene/cc-pVDZ MP2 IQA was killed on 8 GB before); the SCF is repeated on every rank; the engine's ray-based QTAIM (catrina-engine) is not distributed over MPI (it uses the cores of one node) | --iqa: accepted: rhf, uhf, rks, uks, dhf with nr, dc; IQA exists for nonrelativistic rhf/uhf/rks/uks states and for four-component Dirac-Coulomb DHF with point nuclei; not for X2C/DKH/ZORA (nonlocal or gauge-dependent operators), DKS, Gaunt/Breit or correlated relativistic densities
- tests: test_mpi_iqa
- benchmark: none
- measured: validation not run; smoke not run
- repair: for E4: a benchmark campaign over >= 10 systems, sizes and electronic states

### MPI-distributed correlated methods and GPU kernels beyond J/K and QTAIM density products

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: correlated methods run on one node (OpenMP); no GPU hardware was available to test further kernels
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

### Benchmark sets from ACCDB (GMTKN55, W4-11/W4-17, MGCDB84, Minnesota): fetch, run, statistics

- status / evidence: **native / E4** (benchmark campaign: >= 10 systems with statistics against references, reproducible by a shipped tool)
- command: `catrina-benchsets run GMTKN55 W4-11 --xc pbe0 --dispersion d3bj --basis def2-tzvp`
- code: src/catrina/benchsets.py
- dependencies: pyscf, pyscf.dispersion
- restrictions: W4-11 (140 atomization energies), PBE0-D3(BJ)/def2-TZVP: MD -1.61, MAD 3.77, RMSD 5.47 kcal/mol, against published PBE0 MADs of 3.5-3.7 kcal/mol (large bases); ACCDB (GPL-3.0) is fetched by the user, not shipped; its unnumbered W4-11 geometries are in bohr (recognized). Other subsets: run, not yet benchmarked here
- tests: test_benchsets
- benchmark: validation/benchsets/W4-11_pbe0-d3bj_def2-tzvp.json (140 systems; MAD 3.77 kcal/mol (PBE0-D3(BJ)/def2-TZVP))
- measured: validation not run; smoke not run
- repair: none known (E4)

### NIST CCCBDB comparisons, WTMAD-2 over all of GMTKN55

- status / evidence: **absent / E0** (no evidence)
- command: none
- code: -
- dependencies: -
- restrictions: the tool runs any subset; a full GMTKN55 campaign has not been run
- tests: none
- benchmark: none
- measured: validation not run; smoke not run
- repair: not implemented: design, implement and validate (or integrate a mature external engine)

