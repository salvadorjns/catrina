# CATRINA smoke run: every atlas route on small molecules

- 1.0.0 (build 2223dff 2026-12-30 (working tree))

- ran: 163
- needs prepared inputs: 26
- refused: 2
- FAILED: 1

| entry | state | s | peak MB | command |
|---|---|---|---|---|
| RHF | ran | 0.9 | 133.8 | `catrina-scf mol.xyz --method rhf --basis def2-svp` |
| UHF | ran | 1.1 | 133.7 | `catrina-scf mol.xyz --method uhf --basis def2-svp` |
| ROHF | ran | 1.0 | 130.9 | `catrina-methods rohf mol.xyz --multiplicity 3` |
| GHF (generalized, spinor) | ran | 1.1 | 134.8 | `catrina-scf mol.xyz --method ghf --basis def2-svp` |
| DHF (four-component Dirac-Hartree-Fock) | ran | 9.2 | 162.3 | `catrina-scf mol.xyz --method dhf --basis dyall-v2z` |
| RKS / UKS / GKS | ran | 1.8 | 166.6 | `catrina-scf mol.xyz --method rks --xc pbe0 --basis def2-svp` |
| DKS (four-component Kohn-Sham) | ran | 25.1 | 1361.5 | `catrina-scf mol.xyz --method dks --xc pbe0 --basis dyall-v2z` |
| ROKS | ran | 1.4 | 163.3 | `catrina-methods roks mol.xyz --multiplicity 3 --xc pbe0` |
| LDA, GGA, meta-GGA, hybrids, range-separated hybrids | ran | 1.6 | 166.9 | `catrina-scf mol.xyz --method rks --xc wb97x` |
| Double hybrids (B2PLYP, DSD-*) | ran | 1.8 | 167.4 | `catrina-scf mol.xyz --method rks --xc b2plyp --basis def2-svp` |
| Dispersion D3(0/BJ/M/OP, ATM), D4 | ran | 1.3 | 169.6 | `catrina-scf mol.xyz --method rks --xc pbe0 --dispersion d3bj` |
| Spin-DFT | ran | 1.8 | 173.5 | `catrina-scf mol.xyz --method uks --xc pbe0` |
| Maximum-overlap method (core holes, Delta-SCF) | ran | 1.2 | 134.6 | `catrina-methods xps mol.xyz --atom 1` |
| Initial guesses (minao, SAP, Hueckel, atom) | ran | 0.9 | 133.9 | `catrina-scf mol.xyz --method rhf --guess sap` |
| Density fitting, Cholesky, seminumerical exchange | ran | 1.1 | 134.7 | `catrina-scf mol.xyz --method rhf --eri cd` |
| SCF convergence safeguards (level shift, damping, DIIS reset, rescue) | ran | 24.3 | 1361.2 | `catrina-scf mol.xyz --method dks --xc pbe --basis dyall-v2z` |
| MP2 (RMP2, UMP2, spinor MP2) | ran | 0.9 | 148.6 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp2` |
| SCS-MP2, SOS-MP2 | ran | 0.9 | 137.1 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation scs-mp2` |
| MP2.5, MP3 | ran | 2.6 | 455.6 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp3` |
| MP4(DQ), MP4(SDQ), MP4(SDTQ) | ran | 3.7 | 564.5 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp4` |
| RO-MP2 (RMP2 of Knowles et al.) | ran | 0.9 | 178.2 | `catrina-methods romp2 mol.xyz --multiplicity 2` |
| MP2-F12/3C(FIX) with CABS singles | ran | 9.3 | 654.0 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz-f12 --frozen-core auto --correlation mp2-f12` |
| CASPT2 (internally contracted) | ran | 121.5 | 475.1 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation caspt2 --cas 2,2` |
| NEVPT2 (strongly contracted) | ran | 1.2 | 150.1 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation nevpt2 --cas 2,2` |
| MS-CASPT2 and XMS-CASPT2 on SCF or SA-CASSCF orbitals (SS-SR contraction, level shift) | ran | 321.0 | 557.8 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --point-nucleus --correlation xms-caspt2 --cas 2,2 --corr-roots 2 --pt2-orbitals sa-casscf` |
| QD-NEVPT2 and PC-NEVPT2 (fully internally contracted, Dyall H0) | ran | 49.3 | 274.4 | `catrina-scf mol.xyz --method rhf --basis 6-31g --point-nucleus --correlation qd-nevpt2 --cas 2,2 --corr-roots 2 --pt2-orbitals sa-casscf` |
| CIS | ran | 5.2 | 172.2 | `catrina-scf mol.xyz --method rhf --basis def2-svp --excited 5 --tda` |
| CISD, CISD+Q (Davidson) | ran | 20.7 | 517.6 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation cisd+q` |
| Truncated CI of any level: CID, CISDT, CISDTQ, CISDTQP | ran | 1.3 | 129.5 | `catrina-methods ci mol.xyz --basis sto-3g --ci-level cisdtq --frozen-core` |
| FCI | ran | 18.7 | 452.7 | `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation fci` |
| Heat-bath selected CI + PT2 | ran | 306.0 | 952.0 | `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation hci` |
| CIPSI (selection by the second-order energy, extrapolation to E_PT2 = 0) | ran | 268.4 | 1512.5 | `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation cipsi --cipsi-pt2 1e-5` |
| CASCI, CASSCF, RASSCF, GASSCF | ran | 2.4 | 150.4 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation casscf --cas 2,2` |
| MRCISD (uncontracted) | ran | 30.3 | 262.9 | `catrina-scf mol.xyz --method rhf --basis 6-31g --correlation mrcisd --cas 2,2` |
| CCD, CCSD | ran | 1.0 | 152.2 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd` |
| CCSD(T) | ran | 1.0 | 152.1 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd(t)` |
| CCSDT, CCSDT(Q), CCSDTQ (general order) | ran | 15.6 | 208.0 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsdt` |
| QCISD, QCISD(T) | ran | 1.0 | 141.9 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation qcisd(t)` |
| Brueckner CCD, BCCD(T) | ran | 1.3 | 142.6 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation bccd(t)` |
| Coupled-pair: LCCD, LCCSD (CEPA(0)), CEPA(1), CEPA(3), ACPF, AQCC | ran | 12.2 | 517.5 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation aqcc` |
| Orbital-optimized MP2 (OMP2) | ran | 0.7 | 133.2 | `catrina-methods omp2 mol.xyz` |
| Pair CC (pCCD/AP1roG) and DOCI | ran | 6.1 | 513.3 | `catrina-methods pccd mol.xyz --check` |
| Local natural orbital CCSD(T) (LNO-CCSD(T)) | ran | 2.3 | 142.0 | `catrina-scf mol.xyz --method rhf --basis 6-31g --frozen-core auto --correlation lno-ccsd(t) --lno-thresh 1e-5` |
| PNO-LMP2 (pair natural orbitals, Delta E_PNO, pair prescreening) | ran | 0.9 | 139.1 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --frozen-core auto --correlation pno-mp2 --pno-thresh 1e-8` |
| Frozen natural orbitals / spinors | ran | 1.0 | 149.8 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd(t) --fno 1e-4` |
| DMRG (MPS/MPO) | ran | 11.4 | 413.3 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation dmrg --cas 6,6 --dmrg-bond-dim 200` |
| DMET, one-shot and self-consistent (FCI impurity solver) | needs prepared inputs |  |  | `h8.xyz` |
| Automatic active-space selection | ran | 1.8 | 150.4 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation casscf --cas 4,4 --cas-guess auto` |
| Phaseless AFQMC (RHF/UHF trial) with blocking error bars | ran | 29.1 | 321.6 | `catrina-methods afqmc lih.xyz --basis sto-3g --afqmc-blocks 100` |
| Initiator FCIQMC (integer walkers, shift and projected energy) | ran | 65.4 | 228.8 | `catrina-methods fciqmc mol.xyz --basis sto-3g --fciqmc-initiator 0` |
| VMC and fixed-node DMC (Slater-Jastrow, tau -> 0) | needs prepared inputs |  |  | `he.xyz` |
| Multiconfiguration pair-density functional theory (MC-PDFT) | ran | 0.8 | 170.0 | `catrina-methods mcpdft mol.xyz --cas 2,2` |
| Direct RPA correlation energy | ran | 0.7 | 133.6 | `catrina-methods rpa mol.xyz` |
| G0W0 and evGW quasiparticle energies | ran | 0.8 | 132.1 | `catrina-methods gw mol.xyz` |
| GW-BSE excitations (BSE@G0W0) | ran | 0.8 | 134.3 | `catrina-methods bse mol.xyz` |
| ADC(2), ADC(2)-X, ADC(3): IP, EA, EE, CVS-IP | ran | 0.7 | 132.4 | `catrina-methods adc mol.xyz --type ip` |
| AGF2 (auxiliary second-order Green's function) | ran | 1.5 | 154.2 | `catrina-methods agf2 mol.xyz` |
| Particle-particle RPA (correlation, double ionization/addition, excitations from N-2) | ran | 8.1 | 303.6 | `catrina-methods pprpa mol.xyz --check` |
| RPA + SOSEX (ring CCD) | ran | 0.8 | 134.7 | `catrina-methods sosex mol.xyz` |
| Static/dynamic correlation diagnostics (T1, D1, D2, NOON) | ran | 1.1 | 152.3 | `catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation ccsd` |
| Relativistic correlation (2c, 4c no-pair) | ran | 1.0 | 160.7 | `catrina-scf h2.xyz --method dhf --basis cc-pvdz --correlation ccsd(t)` |
| Nonrelativistic Schroedinger | ran | 0.8 | 134.1 | `catrina-scf mol.xyz --method rhf --hamiltonian nr` |
| First-order Pauli corrections (mass-velocity, Darwin) | ran | 1.2 | 223.5 | `catrina-scf mol.xyz --method rhf --pauli` |
| Breit-Pauli spin-orbit mean field (SOMF, perturbative) | ran | 3.7 | 916.3 | `catrina-methods finestructure cl.xyz --basis unc-cc-pvtz` |
| Douglas-Kroll-Hess DKH1-DKH5 (scalar) | ran | 0.8 | 134.3 | `catrina-scf mol.xyz --method rhf --hamiltonian dkh2` |
| ZORA scalar and spin-orbit | ran | 2.1 | 206.9 | `catrina-scf mol.xyz --method ghf --hamiltonian zora-so` |
| Spin-free X2C-1e | ran | 0.7 | 134.9 | `catrina-scf mol.xyz --method rhf --hamiltonian sfx2c1e` |
| X2C-1e with spin-orbit | ran | 0.9 | 137.7 | `catrina-scf mol.xyz --method ghf --hamiltonian x2c1e` |
| Screened-nucleus spin-orbit (SNSO) | ran | 0.9 | 137.7 | `catrina-scf mol.xyz --method ghf --hamiltonian x2c1e-snso` |
| Dirac-Coulomb | ran | 7.2 | 162.1 | `catrina-scf mol.xyz --method dhf --basis dyall-v2z` |
| Dirac-Coulomb-Gaunt | ran | 23.5 | 166.7 | `catrina-scf mol.xyz --method dhf --basis dyall-v2z --interaction gaunt` |
| Dirac-Coulomb-Breit | ran | 72.2 | 169.9 | `catrina-scf mol.xyz --method dhf --basis dyall-v2z --interaction breit` |
| Effective QED: Uehling, Flambaum-Ginges self-energy, Wichmann-Kroll | ran | 22.2 | 254.9 | `catrina-scf mol.xyz --method dhf --basis dyall-v2z --qed` |
| Finite nucleus: Gaussian and Fermi | ran | 2.7 | 197.0 | `catrina-scf mol.xyz --method dhf --nucleus fermi` |
| Nuclear recoil (normal and specific mass shifts) | ran | 0.9 | 134.0 | `catrina-scf mol.xyz --method rhf --recoil` |
| Superheavy elements Z = 119-172 | ran | 2.5 | 141.7 | `catrina-scf mol.xyz --method dhf` |
| Spin-orbit in correlated and excited states | ran | 15.0 | 177.1 | `catrina-scf mol.xyz --method ghf --hamiltonian x2c1e --excited 5` |
| Spin-orbit in NMR shielding (four-component DHF, all orders) | needs prepared inputs |  |  | `hf.xyz` |
| Gaussian bases of the Basis Set Exchange (Pople, cc, def2, ANO, Dyall, x2c, -DK), offline | ran | 1.1 | 145.2 | `catrina-scf mol.xyz --method rhf --basis cc-pvtz` |
| Decontracted bases, kinetic balance (RKB) of contracted bases | ran | 8.5 | 162.0 | `catrina-scf mol.xyz --method dhf --basis dyall-v2z --dhf-kinetic-balance uncontract` |
| GIAO (London orbitals) | ran | 0.8 | 134.7 | `catrina-scf mol.xyz --method rhf --nmr` |
| Auxiliary bases for RI/DF | ran | 0.8 | 134.5 | `catrina-scf mol.xyz --method rhf --eri df` |
| Complete-basis-set extrapolation (X^-3, power, Karton-Martin, Feller) | ran | 3.4 | 349.4 | `catrina-cbs mol.xyz --family cc-pV{X}Z --cardinals 3,4` |
| Counterpoise correction of BSSE (Boys-Bernardi) | ran | 1.7 | 167.0 | `catrina-cp dimer.xyz --fragments 1-3,4-6 --basis aug-cc-pvdz` |
| Explicitly correlated (F12) bases | ran | 42.5 | 4294.7 | `catrina-scf mol.xyz --basis cc-pvtz-f12 --correlation mp2-f12` |
| IR: harmonic frequencies, normal modes, intensities | ran | 3.1 | 139.9 | `catrina-scf mol.xyz --method rhf --frequencies` |
| Raman activities | ran | 3.9 | 142.6 | `catrina-scf mol.xyz --method rhf --frequencies --raman` |
| UV-Vis: TDHF/TDDFT (RPA, TDA), singlets/triplets, spin-orbit | ran | 5.9 | 194.9 | `catrina-scf mol.xyz --method rks --xc pbe0 --excited 10` |
| Fluorescence (excited-state minimum, emission, Stokes shift, radiative rate); T1 emission energy | ran | 84.0 | 385.9 | `catrina-methods emission mol.xyz --method rks --xc pbe0` |
| Phosphorescence rates (SOMF couplings, TDA states, first-order perturbation; SO-CIS check) | ran | 2.8 | 197.8 | `catrina-methods phosphorescence mol.xyz --method rks --xc pbe0` |
| NMR shielding (GIAO), NICS | ran | 0.9 | 134.5 | `catrina-scf mol.xyz --method rhf --nmr` |
| Orbital NMR shielding of open shells (UHF/UKS, GIAO) | ran | 0.9 | 134.3 | `catrina-scf mol.xyz --method uhf --multiplicity 2 --nmr` |
| Frequency-dependent magnetizability (TDHF/RPA, common gauge) | ran | 1.0 | 131.2 | `catrina-methods magnetizability mol.xyz --basis 6-31g* --omegas 0,0.1` |
| Paramagnetic NMR shielding (orbital + contact + pseudocontact, ZFS for S > 1/2) | ran | 1.2 | 137.6 | `catrina-scf mol.xyz --method uhf --multiplicity 2 --pnmr 2` |
| NMR spin-spin couplings | ran | 0.9 | 135.6 | `catrina-scf mol.xyz --method rhf --ssc all` |
| Relativistic NMR shielding: four-component DHF, restricted magnetic balance, London orbitals | needs prepared inputs |  |  | `hf.xyz` |
| Four-component DKS NMR shielding (London orbitals, RMB, XC basis terms, multicollinear kernel) | needs prepared inputs |  |  | `hf.xyz` |
| Two-component (X2C-1e) NMR shielding by finite fields with field-dependent decoupling | needs prepared inputs |  |  | `hcl.xyz` |
| EPR g tensor (four-component Kramers doublets) | ran | 2.8 | 141.0 | `catrina-scf mol.xyz --method dhf --multiplicity 2 --gtensor` |
| EPR hyperfine A tensor (four-component) | ran | 3.8 | 140.6 | `catrina-scf mol.xyz --method dhf --multiplicity 2 --hyperfine 1` |
| Zero-field splitting (spin-spin part) | ran | 1.0 | 214.7 | `catrina-methods zfs mol.xyz --multiplicity 3 --method uhf` |
| Moessbauer: quadrupole splitting (EFG) | ran | 4.0 | 147.2 | `catrina-scf mol.xyz --method dhf --efg` |
| Electronic circular dichroism (rotatory strengths, length and velocity forms) | ran | 0.9 | 131.9 | `catrina-methods ecd mol.xyz --nroots 10` |
| XPS core binding energies (Delta-SCF/MOM, CVS-ADC(2)) | ran | 1.0 | 135.1 | `catrina-methods xps mol.xyz --atom 1` |
| XAS (CVS-TDA/TDDFT) and XES (core-hole ground-state-orbital model) | ran | 3.1 | 579.6 | `catrina-methods xas mol.xyz --method rks --xc bhandhlyp --atom 1` |
| Rotational constants | ran | 3.1 | 139.7 | `catrina-scf mol.xyz --method rhf --frequencies` |
| Magnetically induced current density (GIAO), plane integrals, 2D/3D maps | ran | 8.6 | 422.9 | `catrina-scf mol.xyz --method rhf --current-density` |
| Current density of open shells (UHF) and its spin part | ran | 7.9 | 424.3 | `catrina-scf mol.xyz --method uhf --current-density` |
| Scalar-relativistic current density (sfX2C, DKH) | ran | 7.2 | 423.4 | `catrina-scf mol.xyz --method rhf --hamiltonian sfx2c1e --current-density` |
| Four-component induced current density (RMB, London spinors, spin-orbit to all orders) | needs prepared inputs |  |  | `bz.xyz` |
| QTAIM: critical points, bond paths, basins, properties (four-component, X2C, NR) | needs prepared inputs |  |  | `mol.gbw` |
| IQA (nonrelativistic) | refused (stated reason) | 8.8 | 1707.6 | `catrina-scf mol.xyz --method rhf --iqa qtaim` |
| Relativistic IQA: four-component Dirac-Hartree-Fock | ran | 62.5 | 2310.0 | `catrina-scf mol.xyz --method dhf --iqa becke` |
| ELF topology (attractors, basins, synaptic order) | ran | 3.2 | 188.8 | `catrina-scf mol.xyz --method rhf --elf-basins` |
| LOL, NCI/RDG, IRI, IGMH, MEP | needs prepared inputs |  |  | `mol_scf.molden` |
| Natural bond orbitals: Lewis structure, hybrids, E(2) | ran | 0.9 | 160.2 | `catrina-methods nbo mol.xyz --method rks --xc b3lyp --basis 6-31g*` |
| IAO/IBO | ran | 1.3 | 136.0 | `catrina-scf mol.xyz --method rhf --ibo` |
| Delocalization, multicenter and aromaticity indices (DI, MCI, Iring, PDI, HOMA) | ran | 7.0 | 681.5 | `catrina-scf benzene.xyz --method rhf --aromaticity 1,2,3,4,5,6` |
| Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network | FAILED (exit 1) | 0.1 | 33.5 | `catrina-ldm h2o_catrina_v1.0.0_artifacts --superatoms 2,3` |
| Charges: Mulliken, NPA, Hirshfeld, VDD, CHELPG, MSK, QTAIM | ran | 2.4 | 161.1 | `catrina-scf mol.xyz --method rhf --charges all` |
| Loewdin charges (all Hamiltonians, 4c layout) | ran | 2.8 | 143.2 | `catrina-scf mol.xyz --method dhf --charges lowdin` |
| CM5 charges (Hirshfeld mapped by Charge Model 5) | ran | 1.4 | 169.2 | `catrina-scf mol.xyz --method rks --xc b3lyp --charges cm5` |
| Iterative Hirshfeld (Hirshfeld-I) charges | ran | 1.0 | 150.2 | `catrina-scf mol.xyz --charges hirshfeld-i` |
| Conceptual DFT: Fukui functions (condensed, on a grid) | ran | 8.6 | 180.6 | `catrina-scf mol.xyz --method rks --xc pbe0 --fukui` |
| Conceptual DFT: chemical potential, hardness, softness, electrophilicity, local softness | ran | 7.6 | 182.0 | `catrina-scf mol.xyz --method rks --xc pbe0 --fukui` |
| Conceptual DFT: dN_max, electrodonating/electroaccepting powers, nucleofugality, electrofugality | ran | 7.7 | 179.1 | `catrina-scf mol.xyz --method rks --xc pbe0 --fukui` |
| Conceptual DFT: dual descriptor, philicity, relative electro/nucleophilicity, Parr functions, frontier-orbital Fukui, Koopmans variants | ran | 3.8 | 171.6 | `catrina-scf mol.xyz --method rhf --fukui` |
| Conceptual DFT: condensed linear response function, Fukui potential | ran | 1.0 | 155.0 | `catrina-methods chi mol.xyz` |
| SAPT0 (all terms: elst10, exch10 S^inf and S^2, ind20,r, exch-ind20,r, delta HF, disp20, exch-disp20) | ran | 9.8 | 1614.1 | `catrina-methods sapt dimer.xyz --fragment 1-3 --basis aug-cc-pvdz --frozen-core` |
| Bond analysis of dimers (all AIMAll properties, Ehrenfest/Feynman forces) | ran | 2.1 | 224.2 | `catrina-scf mol.xyz --method rhf --bond-analysis` |
| Molecules, ions, radicals, complexes, clusters | ran | 0.8 | 134.0 | `catrina-scf mol.xyz --method uhf` |
| Crystals, slabs, chains (1D/2D/3D) with Gaussian orbitals and GTH pseudopotentials: HF and KS with k-point sampling | ran | 50.6 | 628.1 | `catrina-periodic --preset si-diamond --kmesh 3,3,3` |
| Band structures and densities of states | ran | 56.6 | 1743.7 | `catrina-periodic --preset si-diamond --bands --dos` |
| Periodic MP2 (k points) and DFT+U | ran | 126.0 | 2691.7 | `catrina-periodic --preset si-diamond --method rhf --mp2` |
| Periodic CCSD (k points) | ran | 10.8 | 164.2 | `catrina-periodic --preset lih-rocksalt --method rhf --ccsd --basis gth-szv --kmesh 1,1,1` |
| Born-Oppenheimer MD (velocity Verlet), Bussi and Berendsen thermostats | ran | 6.6 | 139.8 | `catrina-scf mol.xyz --method rhf --md 50` |
| Fewest-switches surface hopping and Ehrenfest dynamics (two-state models), exact wave packets | ran | 54.6 | 41.1 | `catrina-qdyn tully --model 1 --k 25 --exact` |
| Nonadiabatic dynamics on ab initio curves (FCI + finite-difference-overlap couplings, diatomics) | ran | 92.5 | 136.6 | `catrina-qdyn diatomic-fssh Li,H --mass 40 --ekin 0.4` |
| Multidimensional surface hopping (any dimension; EDC decoherence); on-the-fly SA-CASSCF couplings | ran | 128.2 | 93.8 | `catrina-qdyn lvc-fssh --trajectories 300` |
| Path-integral MD (PILE thermostat, normal modes), centroid-virial kinetic energy | ran | 1.1 | 37.9 | `catrina-qdyn pimd --beads 64 --temperature 300` |
| Reactivity along the reaction path: reaction force, reaction electronic flux, reaction works, profiles of mu, eta, omega, charges and Fukui functions | needs prepared inputs |  |  | `ts.json` |
| Real-time TDHF/TDDFT (fixed nuclei): kick spectra, laser pulses, time-dependent charges, populations and frontier descriptors | ran | 1.4 | 133.1 | `catrina-rt mol.xyz --basis sto-3g --kick 1e-4` |
| Classical MD of rigid TIP3P water (RATTLE, NVE / stochastic velocity rescaling), g_OO(r) | ran | 87.8 | 73.1 | `catrina-multiscale md --n-side 4` |
| General force fields for organic molecules (MMFF94/94s, UFF) and their MD | ran | 1.6 | 116.8 | `catrina-multiscale ff CCCC --md-steps 4000` |
| Transition-state search (P-RFO, Bofill) | needs prepared inputs |  |  | `guess.xyz` |
| NEB with climbing image (QST2/QST3) | needs prepared inputs |  |  | `R.xyz, P.xyz` |
| Intrinsic reaction coordinate | needs prepared inputs |  |  | `guess.xyz` |
| Reaction networks: master equation (exact), rate equations, kinetic Monte Carlo, time scales | needs prepared inputs |  |  | `net.yaml` |
| Canonical variational TST along the IRC (projected Hessians) | needs prepared inputs |  |  | `ts.json, r_scf.json` |
| Double-ended growing-string method with climbing node | needs prepared inputs |  |  | `r.xyz, p.xyz` |
| Multidimensional nuclear tunnelling along the IRC: zero- and small-curvature (ZCT, SCT) | needs prepared inputs |  |  | `ts.json, r_scf.json` |
| One-dimensional tunnelling: exact quantum kappa, uniform semiclassical kappa, ring-polymer instanton | ran | 3.5 | 83.5 | `catrina-tunnel eckart --barrier 10 --imag-freq 1500` |
| RPMD rate theory (Bennett-Chandler, centroid PMF by exact free-ring-polymer sampling) | ran | 1.7 | 64.0 | `catrina-tunnel eckart --barrier 12.55 --imag-freq 1097 --temperatures 300 --rpmd 32` |
| Large-curvature tunnelling (straight lines) and muOMT along the IRC | needs prepared inputs |  |  | `ts_ts.json, r_scf.json` |
| Electron-transfer rates: Marcus, Marcus-Levich-Jortner, exact golden rule of displaced oscillators, Landau-Zener transmission and adiabaticity, McConnell superexchange | ran | 0.1 | 32.9 | `catrina-et rate --model mlj --coupling 10 --dG -0.4 --reorganization 0.2 --mode 1500,1.0` |
| Electronic couplings: two-state splitting and generalized Mulliken-Hush from SA-CASSCF/NEVPT2 | ran | 5.0 | 191.2 | `catrina-et coupling dimer.xyz --charge 1 --basis aug-cc-pvdz` |
| Relativistic scattering and tunnelling: one-dimensional Dirac equation, stationary (transfer matrix) and time-dependent (split operator), transmission, reflection, Klein regime | ran | 0.1 | 34.3 | `catrina-tunnel dirac --V0 2 --width 1 --kinetic 0.5,1.5,3` |
| Transition-state theory rate constants; Wigner and Eckart tunnelling | needs prepared inputs |  |  | `R.json, TS.json, P.json` |
| Bond scans (dissociation curves) | ran | 2.1 | 168.3 | `catrina-scf mol.xyz --method rhf --scan 1,2,0.9,3.0,12` |
| Genetic algorithm for clusters | ran | 1.3 | 120.0 | `catrina-ga LJ13` |
| Docking (Lamarckian GA, quantum rescoring) | needs prepared inputs |  |  | `host.xyz, lig.xyz` |
| C-PCM, COSMO, IEF-PCM, SS(V)PE | ran | 0.8 | 166.3 | `catrina-scf mol.xyz --method rhf --pcm IEF-PCM --solvent water` |
| SMD solvation free energies | ran | 2.0 | 273.2 | `catrina-methods smd mol.xyz --method rks --xc m05-2x --basis 6-31g*` |
| COSMO-RS family: COSMO-SAC 2002 and COSMO-SAC-dsp activity coefficients | ran | 6.5 | 489.6 | `catrina-methods cosmosac solute.xyz --solvent water.xyz --basis def2-tzvp` |
| Electrostatic embedding (point charges, QM/MM without the MM part) | needs prepared inputs |  |  | `mol.xyz, q.txt` |
| ONIOM2 with hydrogen link atoms (any two PySCF levels) | ran | 0.7 | 129.3 | `catrina-multiscale oniom solute.xyz --model 2,6 --cuts 2-1` |
| QM/MM electrostatic embedding in TIP3P water | ran | 0.5 | 121.2 | `catrina-multiscale qmmm dimer.xyz --nqm 3` |
| Frozen-density embedding | needs prepared inputs |  |  | `mol.xyz, env.xyz` |
| Density matrix embedding theory (one-shot, FCI impurity solver, chemical-potential fit) | ran | 0.6 | 129.5 | `catrina-methods dmet h6.xyz --basis sto-3g --dmet-fragments size:1` |
| Uniform electric field (all Hamiltonians, before decoupling) | ran | 0.7 | 134.4 | `catrina-scf mol.xyz --method rhf --field 0,0,0.001` |
| Dipole moment (finite field, all Hamiltonians) | ran | 2.1 | 142.7 | `catrina-scf mol.xyz --method dhf --field 0,0,0.001` |
| Static polarizability (analytic and finite field) | ran | 0.8 | 134.6 | `catrina-scf mol.xyz --method rhf --polarizability` |
| Static first hyperpolarizability beta | ran | 1.8 | 132.8 | `catrina-methods hyperpol mol.xyz` |
| Molecular electron-phonon couplings | ran | 1.3 | 138.2 | `catrina-methods eph mol.xyz --check` |
| Electric field gradients (NR, X2C, 4c) | ran | 4.3 | 146.1 | `catrina-scf mol.xyz --method dhf --efg` |
| Magnetizability (GIAO) | ran | 0.8 | 136.1 | `catrina-scf mol.xyz --method rhf --magnetizability` |
| Geometry optimization (any level) | ran | 1.3 | 138.8 | `catrina-scf mol.xyz --method rhf --optimize` |
| Thermochemistry (ZPE, H, S, G; RRHO) | ran | 2.5 | 139.7 | `catrina-scf mol.xyz --method rhf --frequencies` |
| Equilibrium constants K_p, K_c from thermochemistry | needs prepared inputs |  |  | `a.json, b.json` |
| Natural orbitals and occupations | ran | 0.9 | 142.8 | `catrina-scf mol.xyz --method rhf --natural-orbitals ccsd` |
| Gaussian-process potential-energy surfaces (Matern-5/2 ARD, analytic forces) | ran | 3.3 | 131.3 | `catrina-ml mol.xyz --method rhf --basis sto-3g` |
| Active learning and uncertainty quantification of GP surfaces | ran | 3.6 | 132.1 | `catrina-ml mol.xyz` |
| Quantum computing: Jordan-Wigner qubit Hamiltonian, Pauli strings, VQE-UCCSD, phase estimation (exact state-vector simulation) | ran | 0.6 | 129.4 | `catrina-quantum h2.xyz --vqe --qpe 10` |
| Wave-function files: Molden, WFX/WFN, cube, CATRINA checkpoints | ran | 0.8 | 145.7 | `catrina-scf mol.xyz --method rhf --wfx` |
| Readers of ORCA .gbw and other programs' files | needs prepared inputs |  |  | `mol.gbw` |
| QCSchema output (AtomicResult of catrina-scf results) | needs prepared inputs |  |  | `mol_rhf_scf.json, mol_qcschema.json` |
| TREXIO export of any wave function CATRINA reads | needs prepared inputs |  |  | `mol_scf.molden` |
| Per-result certificate (what was checked and what was not) | ran | 0.7 | 133.9 | `catrina-scf mol.xyz --method rhf --basis sto-3g` |
| Input cards in three spellings: ORCA-style keywords, CATRINA keywords (%options), YAML/JSON | ran | 0.5 | 114.7 | `catrina-job h2.cin --convert yaml` |
| Platform check: atlas, self-test, validation, environment and a scheduler round trip in one archive | ran | 247.7 | 1710.3 | `catrina-platform-check --quick --no-self-test` |
| Distributed-memory (MPI) SCF of one molecule over several nodes (RHF/UHF/RKS/UKS) | ran | 1.4 | 186.6 | `catrina-mpi run mol.xyz --method rks --xc pbe0 --basis def2-svp` |
| Benchmark sets from ACCDB (GMTKN55, W4-11/W4-17, MGCDB84, Minnesota): fetch, run, statistics | refused (stated reason) | 0.1 | 17.3 | `catrina-benchsets run GMTKN55 W4-11 --xc pbe0 --dispersion d3bj --basis def2-tzvp` |

## Failures

- Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network:                             + (f"; several states inside, name one of: {', '.join(str(h.parent.name) for h in hits)}" /                                if hits else "")) / FileNotFoundError: h2o_catrina_v1.0.0_artifacts: no QTAIM state (atomic_properties.csv + delocalization_pairs.csv)
