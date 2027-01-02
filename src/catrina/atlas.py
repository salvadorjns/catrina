"""The CATRINA Scientific Capability Atlas: what the program computes, how well we know it works, and what it
does not compute - checked against the code, not written from memory.

Every entry is one method, Hamiltonian, basis family, property or analysis of the map of computational chemistry
(electronic structure, correlation, relativity, bases, spectroscopy, topology, extended systems, dynamics and
reactions, environment, properties, machine learning and quantum computing, data and validation). Each entry says

  status    native     CATRINA's own implementation
            delegated  CATRINA runs it through a library it ships with (PySCF, libxc, block2, RDKit, ...): the
                       library named in ``note``
            external   through another program of the cluster (catrina-external: ORCA, Gaussian)
            partial    part of the family exists; ``note`` says which part
            absent     not in CATRINA (``note`` says what to use instead, or why it is not planned)
  evidence  E0 none, E1 runs and gives finite numbers, E2 internal consistency (sum rules, limits, invariances,
            two internal routes agree), E3 agreement with an independent program or a published/exact reference,
            E4 an E3 entry with a reproducible benchmark campaign over >= 10 systems (``benchmark``: the tool)
  route     the command that runs it (checked: the program exists and parses these options)
  tests     the test files whose assertions are the evidence (checked: they exist; ``--run-tests`` runs them)
  refs      the original literature

    catrina-atlas                      # the coverage matrix, family by family
    catrina-atlas --absent             # only what is missing
    catrina-atlas --verify             # check every route and test file against the code
    catrina-atlas --verify --run-tests # ... and run the tests that are the evidence
    catrina-atlas --json atlas.json    # machine-readable
    catrina-atlas --latex atlas.tex    # the chapter of the manual

The atlas cannot claim more than the code does: ``--verify`` fails if a route does not parse, if a test file is
missing, if a native/delegated entry with evidence E2/E3 has no test, or if an absent entry has a route.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUSES = ("native", "delegated", "external", "partial", "absent")
EVIDENCE = {"E0": "no evidence", "E1": "runs, finite numbers", "E2": "internal consistency",
            "E3": "independent program or published/exact reference",
            "E4": "benchmark campaign: >= 10 systems with statistics against references, reproducible by a shipped tool"}
# E4 entries: the tool that reproduces the campaign (relative to the source root) and its systems
BENCHMARKS = {}

FAMILIES = [
    ("scf", "Electronic-structure foundations: Hartree-Fock, Kohn-Sham, DFT"),
    ("correlation", "Electron correlation"),
    ("relativity", "Relativity: Hamiltonians, nuclei, QED, picture change"),
    ("basis", "Basis sets and basis-set convergence"),
    ("spectroscopy", "Spectroscopy and magnetic response"),
    ("topology", "Chemical and topological analysis"),
    ("extended", "Extended systems: crystals, surfaces, materials"),
    ("dynamics", "Dynamics, reactions and kinetics"),
    ("environment", "Solvation, environment and multiscale"),
    ("properties", "Physical and chemical properties"),
    ("ml", "Machine learning and quantum computing"),
    ("data", "Data, interoperability, certification and benchmarks"),
]

S = "catrina-scf mol.xyz"
A = []


def e(fam, item, status, ev, route="", tests="", refs="", note="", bench=None):
    A.append({"family": fam, "item": item, "status": status, "evidence": ev, "route": route,
              "tests": [t.strip() for t in tests.split(",") if t.strip()],
              "refs": [r.strip() for r in refs.split(";") if r.strip()], "note": note, "benchmark": bench})


# ---------------------------------------------------------------------------------------------------- 2.1 SCF
e("scf", "RHF", "native", "E3", f"{S} --method rhf --basis def2-svp", "test_scf_native",
  "Roothaan, Rev. Mod. Phys. 23, 69 (1951)", "own SCF (scf_native); agrees with PySCF to 1e-10 Eh")
e("scf", "UHF", "native", "E3", f"{S} --method uhf --basis def2-svp", "test_scf_native",
  "Pople & Nesbet, J. Chem. Phys. 22, 571 (1954)")
e("scf", "ROHF", "delegated", "E2", "catrina-methods rohf mol.xyz --multiplicity 3", "test_methods_extra",
  "Roothaan, Rev. Mod. Phys. 32, 179 (1960)", "PySCF ROHF (nr, sfx2c1e): <S^2> = S(S+1) exactly, E(ROHF) > E(UHF)")
e("scf", "GHF (generalized, spinor)", "native", "E3", f"{S} --method ghf --basis def2-svp", "test_scf_native",
  "Jimenez-Hoyos, Henderson & Scuseria, J. Chem. Theory Comput. 7, 2667 (2011)")
e("scf", "DHF (four-component Dirac-Hartree-Fock)", "native", "E3", f"{S} --method dhf --basis dyall-v2z",
  "test_scf_native,test_superheavy_dirac,test_dirac_kinetic_balance", "Grant, Relativistic Quantum Theory of "
  "Atoms and Molecules (Springer 2007); Saue, ChemPhysChem 12, 3077 (2011)",
  "own 4c SCF (scf_dirac); one-electron ions against the radial Dirac equation")
e("scf", "RKS / UKS / GKS", "native", "E3", f"{S} --method rks --xc pbe0 --basis def2-svp", "test_scf_native",
  "Kohn & Sham, Phys. Rev. 140, A1133 (1965)", "functionals from libxc through PySCF's numint")
e("scf", "DKS (four-component Kohn-Sham)", "native", "E2", f"{S} --method dks --xc pbe0 --basis dyall-v2z",
  "test_scf_native,test_hamiltonians", "Saue & Helgaker, J. Comput. Chem. 23, 814 (2002)")
e("scf", "ROKS", "delegated", "E2", "catrina-methods roks mol.xyz --multiplicity 3 --xc pbe0", "test_methods_extra", "",
  "PySCF ROKS; the same checks as ROHF")
e("scf", "LDA, GGA, meta-GGA, hybrids, range-separated hybrids", "delegated", "E3", f"{S} --method rks --xc wb97x",
  "test_scf_native,test_response", "Lehtola, Steigemann, Oliveira & Marques, SoftwareX 7, 1 (2018) (libxc)",
  "libxc through PySCF numint, in CATRINA's own SCF")
e("scf", "Double hybrids (B2PLYP, DSD-*)", "native", "E2", f"{S} --method rks --xc b2plyp --basis def2-svp",
  "test_manybody", "Grimme, J. Chem. Phys. 124, 034108 (2006)", "PT2 term of correlation.double_hybrid_pt2")
e("scf", "Dispersion D3(0/BJ/M/OP, ATM), D4", "delegated", "E3", f"{S} --method rks --xc pbe0 --dispersion d3bj",
  "test_dispersion", "Grimme et al., J. Chem. Phys. 132, 154104 (2010); Caldeweyher et al., J. Chem. Phys. 150, 154122 (2019)",
  "simple-dftd3 / dftd4 through pyscf-dispersion; the upstream test-suite energies of B3LYP-D3(BJ), r2SCAN-D3(BJ) "
  "and r2SCAN-D4 reproduced to 1e-7 Eh with CATRINA's parameter choice")
e("scf", "Spin-DFT", "native", "E3", f"{S} --method uks --xc pbe0", "test_scf_native", "", "= UKS")
e("scf", "Current-DFT, ensemble DFT", "absent", "E0")
e("scf", "Orbital-free DFT", "absent", "E0", note="kinetic-energy functionals are not planned: CATRINA is orbital-based")
e("scf", "Maximum-overlap method (core holes, Delta-SCF)", "delegated", "E3", "catrina-methods xps mol.xyz --atom 1",
  "test_methods_extra", "Gilbert, Besley & Gill, J. Phys. Chem. A 112, 13164 (2008)",
  "water O 1s: Delta-SCF 538.9 eV against 539.9 eV gas phase; Koopmans 559 eV")
e("scf", "Orbital-optimized and constrained HF", "absent", "E0")
e("scf", "Semiempirical MNDO, AM1, PM3, PM6, PM7", "absent", "E0", note="use MOPAC; not planned")
e("scf", "GFN-xTB", "absent", "E0", note="candidate: delegation to tblite for prescreening (GA, conformers)")
e("scf", "RDMFT, multicomponent DFT", "absent", "E0")
e("scf", "Initial guesses (minao, SAP, Hueckel, atom)", "native", "E2", f"{S} --method rhf --guess sap",
  "test_scf_native", "Lehtola, J. Chem. Theory Comput. 15, 1593 (2019)")
e("scf", "Density fitting, Cholesky, seminumerical exchange", "native", "E3", f"{S} --method rhf --eri cd",
  "test_scf_native,test_cholesky_4c,test_integral_store", "Beebe & Linderberg, Int. J. Quantum Chem. 12, 683 "
  "(1977); Neese et al., Chem. Phys. 356, 98 (2009)")
e("scf", "SCF convergence safeguards (level shift, damping, DIIS reset, rescue)", "native", "E2",
  f"{S} --method dks --xc pbe --basis dyall-v2z", "test_audit_fixes", "Saunders & Hillier, Int. J. Quantum Chem. 7, 699 (1973)")

# ---------------------------------------------------------------------------------------------------- 2.2 correlation
C = f"{S} --method rhf --basis cc-pvdz --correlation"
e("correlation", "MP2 (RMP2, UMP2, spinor MP2)", "native", "E3", f"{C} mp2", "test_correlated_properties,test_manybody",
  "Moller & Plesset, Phys. Rev. 46, 618 (1934)")
e("correlation", "SCS-MP2, SOS-MP2", "native", "E2", f"{C} scs-mp2", "test_manybody",
  "Grimme, J. Chem. Phys. 118, 9095 (2003); Jung et al., J. Chem. Phys. 121, 9793 (2004)")
e("correlation", "MP2.5, MP3", "native", "E3", f"{C} mp3", "test_manybody",
  "Pitonak et al., ChemPhysChem 10, 282 (2009)")
e("correlation", "MP4(DQ), MP4(SDQ), MP4(SDTQ)", "native", "E3", f"{C} mp4", "test_manybody",
  "Krishnan & Pople, Int. J. Quantum Chem. 14, 91 (1978)")
e("correlation", "MP5 and higher", "absent", "E0", note="FCI/CCSDTQ give the converged limit for small systems")
e("correlation", "RO-MP2 (RMP2 of Knowles et al.)", "delegated", "E3", "catrina-methods romp2 mol.xyz --multiplicity 2",
  "test_oomp2", "Knowles, Andrews, Amos, Handy & Pople, Chem. Phys. Lett. 186, 130 (1991)",
  "PySCF ROMP2 = CATRINA's own orbital-invariant route (non-canonical functional + singles) to 1e-12 Eh for OH")
e("correlation", "MP2-F12/3C(FIX) with CABS singles", "native", "E3",
  f"{S} --method rhf --basis cc-pvdz-f12 --frozen-core auto --correlation mp2-f12", "test_f12",
  "Werner, Adler & Manby, J. Chem. Phys. 126, 164102 (2007); Kong, Bischoff & Valeev, Chem. Rev. 112, 75 (2012)",
  "exact Slater geminal (libcint built with its F12 integrals by catrina-f12 build: git + cmake); water/"
  "cc-pVDZ-F12: MP2 and CABS singles = Psi4/MPQC4 to 1e-10, F12 doubles 4e-5 Eh from Psi4 (its 6-Gaussian "
  "fit); Ne frozen core -0.3197 Eh at QZ-F12 against the -0.320 limit; closed-shell rhf, nonrelativistic only")
e("correlation", "Open-shell MP2-F12/3C(FIX): UHF and semicanonical ROHF (RMP2-F12) references, SP geminal", "native", "E3",
  f"catrina-scf oh.xyz --basis cc-pvtz-f12 --multiplicity 2 --method uhf --correlation mp2-f12 --frozen-core 1",
  "test_f12", "Knizia & Werner, J. Chem. Phys. 128, 154103 (2008); Werner, Adler & Manby, J. Chem. Phys. 126, 164102 (2007)",
  "catrina.f12_open: every closed-shell intermediate per spin block of the two electrons; with the spin-flip geminal on "
  "an RHF reference = the closed-shell code to 1e-14 Eh (MP2, F12 doubles, CABS singles); frozen-core correlation "
  "against MP2 CBS(aug-cc-pVQZ/5Z), cc-pVTZ-F12: OH +1.33, CH2 +0.19, N +0.48 mEh (UHF), +1.33, +0.13, +0.39 (ROHF "
  "vs ROMP2); the SP ansatz (no spin flip, needed for different alpha/beta orbitals) leaves 1.34 mEh for H2O at TZ "
  "where the spin-adapted one leaves 0.00; validation/f12/open_shell_mp2f12.json")
e("correlation", "Scalar-relativistic MP2-F12 (sfX2C-1e)", "native", "E2",
  f"{S} --method rhf --hamiltonian sfx2c1e --basis cc-pvtz-f12 --correlation mp2-f12", "test_f12",
  "Peng & Reiher, Theor. Chem. Acc. 131, 1081 (2012) (sfX2C-1e); Werner, Adler & Manby (2007)",
  "one sfX2C-1e matrix in the OBS + RI basis, SCF redone with its OBS block; the CABS singles equal the OBS -> OBS+RI "
  "lowering of the X2C-HF energy (Ar/cc-pVDZ-F12: -81.4 vs -81.9 mEh: the non-relativistically contracted core); "
  "relativistic shift of the Ar valence MP2 correlation: -0.18 (DZ-F12), -0.14 (TZ-F12) against -0.21 mEh at "
  "CBS(aug-cc-pVQZ/5Z-DK); cusp and commutators non-relativistic, the relativistic coalescence not imposed, no "
  "two-component or 4c F12; validation/f12/ar_sfx2c_mp2f12.json")
e("correlation", "CCSD(T)+F12 in the decoupled (additive) approximation, (T*) scaling", "native", "E3",
  f"{S} --method rhf --basis cc-pvtz-f12 --frozen-core auto --correlation ccsd(t)-f12", "test_f12",
  "Knizia, Adler & Werner, J. Chem. Phys. 130, 054104 (2009) for the (T*) scaling",
  "Ne frozen 1s, valence correlation against CCSD(T)/cc-pV(5,6)Z = -0.322537 Eh (PySCF): cc-pVDZ-F12 +5.7 mEh, "
  "cc-pVTZ-F12 -2.8 mEh, cc-pVQZ-F12 -3.5 mEh (plain CCSD(T)/QZ-F12 +14.6, CCSD(T)/cc-pV5Z +10.9); MP2-F12/QZ-F12 "
  "equals the MP2/cc-pV(5,6)Z limit to 0.2 mEh, so the 3 mEh overshoot is the bias of the additive scheme; closed "
  "shell, nonrelativistic")
e("correlation", "CCSD(T)-F12a and CCSD(T)-F12b (geminal coupled to the CC doubles residual)", "native", "E3",
  f"{S} --method rhf --basis cc-pvdz-f12 --frozen-core auto --correlation ccsd(t)-f12b", "test_f12",
  "Adler, Knizia & Werner, J. Chem. Phys. 127, 221106 (2007); Knizia, Adler & Werner, J. Chem. Phys. 130, 054104 "
  "(2009)",
  "doubles residual + (V + C) T (Eq. 31, V with 1 - |rs><rs|), Hylleraas-type energy with the coupled CCSD "
  "amplitudes (Eq. 41), F12b: + Eq. 42 (checked term by term), (T*) scaling; H2O/aug-cc-pVDZ valence CCSD-F12, "
  "gamma 1.5: F12a -293.46, F12b -287.01 mEh against -293.22, -287.27 in Table I of Knizia et al. (their "
  "geometry, RI basis and Gaussian geminal differ); F12 corrections to the singles residual (Eq. 38) not included; "
  "closed shell, nonrelativistic")
e("correlation", "Open-shell and relativistic CCSD-F12", "absent", "E0",
  note="CCSD(T)-F12a/b are closed-shell and nonrelativistic here")
e("correlation", "CASPT2 (internally contracted)", "native", "E3",
  f"{S} --method rhf --basis cc-pvdz --correlation caspt2 --cas 2,2", "test_caspt2",
  "Andersson, Malmqvist, Roos, Sadlej & Wolinski, J. Phys. Chem. 94, 5483 (1990)")
e("correlation", "NEVPT2 (strongly contracted)", "native", "E3",
  f"{S} --method rhf --basis cc-pvdz --correlation nevpt2 --cas 2,2", "test_mcscf2c",
  "Angeli, Cimiraglia, Evangelisti, Leininger & Malrieu, J. Chem. Phys. 114, 10252 (2001)")
e("correlation", "MS-CASPT2 and XMS-CASPT2 on SCF or SA-CASSCF orbitals (SS-SR contraction, level shift)",
  "native", "E3",
  f"{S} --method rhf --basis cc-pvdz --point-nucleus --correlation xms-caspt2 --cas 2,2 --corr-roots 2 "
  "--pt2-orbitals sa-casscf", "test_ms_caspt2",
  "Finley et al., Chem. Phys. Lett. 288, 299 (1998); Shiozaki et al., J. Chem. Phys. 135, 081106 (2011)",
  "LiH/cc-pVDZ SA-CASSCF(2,2), 2 singlets: MS (state-specific Fock) and XMS = OpenMolcas 23.10 to 5e-7 Eh "
  "(IPEA 0); spin-pure model states selected by <S^2>; one state = IC-CASPT2 (1e-10)")
e("correlation", "QD-NEVPT2 and PC-NEVPT2 (fully internally contracted, Dyall H0)", "native", "E3",
  f"{S} --method rhf --basis 6-31g --point-nucleus --correlation qd-nevpt2 --cas 2,2 --corr-roots 2 "
  "--pt2-orbitals sa-casscf", "test_ms_caspt2",
  "Angeli, Borini, Cestari & Cimiraglia, J. Chem. Phys. 121, 4043 (2004); Angeli, Cimiraglia & Malrieu, J. Chem. "
  "Phys. 117, 9138 (2002)",
  "= Prism (Sokolov group) to 1e-8 (LiH, 2 states) and 2e-8 Eh (water/6-31G CAS(4,4), 3 states), effective "
  "Hamiltonian and its diagonal; determinant formulation: 5 min for 1.1e5 determinants (Prism: seconds)")
e("correlation", "MS-MR contraction, extended MS-CASPT2 with rotated Fock (RMS), QD-SC-NEVPT2", "absent", "E0")
e("correlation", "CIS", "native", "E3", f"{S} --method rhf --basis def2-svp --excited 5 --tda", "test_tddft,test_response",
  "Foresman, Head-Gordon, Pople & Frisch, J. Phys. Chem. 96, 135 (1992)")
e("correlation", "CISD, CISD+Q (Davidson)", "native", "E3", f"{C} cisd+q", "test_manybody",
  "Langhoff & Davidson, Int. J. Quantum Chem. 8, 61 (1974)")
e("correlation", "Truncated CI of any level: CID, CISDT, CISDTQ, CISDTQP", "native", "E3",
  "catrina-methods ci mol.xyz --basis sto-3g --ci-level cisdtq --frozen-core", "test_methods_extra",
  "Knowles & Handy, Chem. Phys. Lett. 111, 315 (1984)",
  "CISD = PySCF CISD to 1e-9 Eh; CISD > CISDT > CISDTQ > FCI; Be CISDTQ = FCI")
e("correlation", "FCI", "native", "E3", f"{S} --method rhf --basis 6-31g --correlation fci", "test_manybody,test_selected_ci",
  "Knowles & Handy, Chem. Phys. Lett. 111, 315 (1984)", "spinor FCI (own); scalar route through PySCF")
e("correlation", "Heat-bath selected CI + PT2", "native", "E3", f"{S} --method rhf --basis 6-31g --correlation hci", "test_selected_ci",
  "Holmes, Tubman & Umrigar, J. Chem. Theory Comput. 12, 3674 (2016)")
e("correlation", "CIPSI (selection by the second-order energy, extrapolation to E_PT2 = 0)", "native", "E3",
  f"{S} --method rhf --basis 6-31g --correlation cipsi --cipsi-pt2 1e-5", "test_advanced_correlation",
  "Huron, Malrieu & Rancurel, J. Chem. Phys. 58, 5745 (1973); Garniron et al., J. Chem. Theory Comput. 15, 3591 (2019)",
  "E_var + E_PT2 = FCI within 5e-8 Eh (LiH/6-31G, stretched N2/STO-3G, H2: exact); any spinor Hamiltonian")
e("correlation", "ASCI and stochastic selected CI", "absent", "E0", note="CIPSI and HCI cover deterministic selection")
e("correlation", "CASCI, CASSCF, RASSCF, GASSCF", "native", "E3",
  f"{S} --method rhf --basis cc-pvdz --correlation casscf --cas 2,2", "test_mcscf2c",
  "Roos, Taylor & Siegbahn, Chem. Phys. 48, 157 (1980); Olsen et al., J. Chem. Phys. 89, 2185 (1988)",
  "own 2c/4c GAS; scalar route through PySCF mcscf")
e("correlation", "MRCISD (uncontracted)", "native", "E2",
  f"{S} --method rhf --basis 6-31g --correlation mrcisd --cas 2,2", "test_integration_ladder",
  "Buenker & Peyerimhoff, Theor. Chim. Acta 35, 33 (1974)")
e("correlation", "Internally contracted MRCI", "absent", "E0")
e("correlation", "CCD, CCSD", "native", "E3", f"{C} ccsd", "test_ccsd,test_ccsd_factorized",
  "Purvis & Bartlett, J. Chem. Phys. 76, 1910 (1982)", "own spinor CCSD; scalar route through PySCF")
e("correlation", "CCSD(T)", "native", "E3", f"{C} ccsd(t)", "test_triples_memory,test_correlated_properties",
  "Raghavachari, Trucks, Pople & Head-Gordon, Chem. Phys. Lett. 157, 479 (1989)")
e("correlation", "CCSDT, CCSDT(Q), CCSDTQ (general order)", "native", "E3", f"{C} ccsdt", "test_cc_general",
  "Kallay & Surjan, J. Chem. Phys. 115, 2945 (2001)", "determinant-based general-order CC")
e("correlation", "CCSDTQP", "absent", "E0")
e("correlation", "QCISD, QCISD(T)", "native", "E2", f"{C} qcisd(t)", "test_manybody",
  "Pople, Head-Gordon & Raghavachari, J. Chem. Phys. 87, 5968 (1987)")
e("correlation", "Brueckner CCD, BCCD(T)", "delegated", "E3", f"{C} bccd(t)", "test_bccd",
  "Handy et al., Chem. Phys. Lett. 164, 185 (1989)",
  "PySCF's Brueckner iterations; two electrons: BCCD = FCI to 5e-10 Eh and (T) = 0; water: singles vanish, "
  "BCCD(T) within 1 mEh of CCSD(T)")
e("correlation", "Coupled-pair: LCCD, LCCSD (CEPA(0)), CEPA(1), CEPA(3), ACPF, AQCC", "native", "E3", f"{C} aqcc",
  "test_manybody", "Wennmohs & Neese, Chem. Phys. 343, 217 (2008); Szalay & Bartlett, Chem. Phys. Lett. 214, 481 (1993)")
e("correlation", "EOM-EE-CCSD (energies, transition moments)", "native", "E3", "", "test_eom_properties",
  "Stanton & Bartlett, J. Chem. Phys. 98, 7029 (1993)", "catrina.correlated_properties.eom_ccsd_spectrum")
e("correlation", "EOM-IP/EA-CCSD, Fock-space (0,1)/(1,0)", "native", "E3", "", "test_eom_ip_ea",
  "Nooijen & Bartlett, J. Chem. Phys. 102, 3629 (1995)")
e("correlation", "EOM-CCSDT", "absent", "E0")
e("correlation", "Orbital-optimized MP2 (OMP2)", "native", "E3", "catrina-methods omp2 mol.xyz", "test_oomp2",
  "Bozkaya, Turney, Yamaguchi, Schaefer & Sherrill, J. Chem. Phys. 135, 104103 (2011)",
  "exact analytic orbital gradient (= finite differences to 1e-9); MP2 at the HF orbitals; E(OMP2) < E(MP2); "
  "same minimum from two starts; closed shells by DF-OMP2 (Bozkaya 2014): = spin-orbital OMP2 up to the DF error "
  "(1e-6 Eh after removing it), gradient = finite differences to 1e-8, benzene/cc-pVDZ in 13 s")
e("correlation", "Pair CC (pCCD/AP1roG) and DOCI", "native", "E3", "catrina-methods pccd mol.xyz --check", "test_pccd",
  "Limacher et al., J. Chem. Theory Comput. 9, 1394 (2013)",
  "DOCI = seniority-zero-masked FCI to 1e-13 Eh; pCCD = DOCI for H2 and within 0.3 mEh for H2O/6-31G; canonical "
  "RHF orbitals (no orbital optimization)")
e("correlation", "Orbital-optimized CC, tailored CC", "absent", "E0")
e("correlation", "Local natural orbital CCSD(T) (LNO-CCSD(T))", "delegated", "E3",
  f"{S} --method rhf --basis 6-31g --frozen-core auto --correlation lno-ccsd(t) --lno-thresh 1e-5",
  "test_advanced_correlation", "Rolik & Kallay, J. Chem. Phys. 135, 104111 (2011); Ye & Berkelbach, J. Chem. "
  "Theory Comput. 20, 8948 (2024)",
  "pyscf-forge (optional; no Windows wheel, built from source elsewhere); vanishing threshold = canonical "
  "DF-CCSD(T) to 1e-6; the error shrinks monotonically with the threshold; closed-shell rhf only")
e("correlation", "PNO-LMP2 (pair natural orbitals, Delta E_PNO, pair prescreening)", "native", "E2",
  f"{S} --method rhf --basis cc-pvdz --frozen-core auto --correlation pno-mp2 --pno-thresh 1e-8", "test_pno",
  "Neese, Wennmohs & Hansen, J. Chem. Phys. 130, 114108 (2009); Pinski, Riplinger, Valeev & Neese, J. Chem. Phys. "
  "143, 034108 (2015)",
  "T_CutPNO -> 0 = canonical MP2 to 5e-12 Eh; water dimer/cc-pVDZ: 4e-6 Eh at 1e-8 (18 of 38 virtuals per pair); "
  "PNOs built in the full virtual space (no PAO domains): not linear scaling")
e("correlation", "DLPNO-CCSD(T) (domain-based) and open-shell local CC", "absent", "E0",
  note="LNO-CCSD(T) (closed shell) and PNO-LMP2 are the local methods CATRINA has; DLPNO through "
       "catrina-external (ORCA)")
e("correlation", "Frozen natural orbitals / spinors", "native", "E2", f"{C} ccsd(t) --fno 1e-4", "test_audit_fixes",
  "Taube & Bartlett, Collect. Czech. Chem. Commun. 70, 837 (2005)")
e("correlation", "Multireference coupled cluster", "absent", "E0")
e("correlation", "DMRG (MPS/MPO)", "delegated", "E3",
  f"{S} --method rhf --basis cc-pvdz --correlation dmrg --cas 6,6 --dmrg-bond-dim 200", "test_cas_starts_dmrg",
  "White, Phys. Rev. Lett. 69, 2863 (1992); Zhai et al., J. Chem. Phys. 159, 234801 (2023) (block2)",
  "block2, installed only when available on the platform; N2 CAS(6,6), M = 200: DMRG = exact CASCI to 3e-13 Eh; "
  "multireference cases beyond exact-CASCI size not yet benchmarked")
e("correlation", "THC-CCSD: least-squares tensor hypercontraction of the particle-particle ladder (nonrelativistic and X2C spinors)", "native", "E3",
  "catrina-methods thc-ccsd h2o.xyz --basis cc-pvdz --frozen-core --check", "test_thc",
  "Hohenstein, Parrish & Martinez, J. Chem. Phys. 137, 044103 (2012); Parrish, Hohenstein, Martinez & Sherrill, "
  "J. Chem. Phys. 137, 224106 (2012); Lu & Ying, J. Comput. Phys. 302, 329 (2015) (interpolative points)",
  "against the CCSD with the ladder from the same DF vectors: water/cc-pVDZ 150 points 1.5e-6 Eh, 200 points "
  "4e-16 (full rank); water/aug-cc-pVDZ 150/250/350 points 1.2e-3/1.0e-4/8e-6 Eh, default threshold 1e-11; HBr/cc-pVDZ X2C-1e spinors (complex): 150 points 2e-8, 250 points 3e-12, imaginary part "
  "< 1e-13; only the O(o^2 v^4) ladder is hypercontracted, the other blocks come from DF vectors (O(o v^3) memory); "
  "Python implementation, slower than PySCF's CCSD for small molecules")
e("correlation", "Tree tensor networks, PEPS; THC of all CCSD blocks (THC-CCSD with O(N^4) scaling)", "absent", "E0")
e("correlation", "DMET, one-shot and self-consistent (FCI impurity solver)", "native", "E3",
  "catrina-methods dmet h8.xyz --basis sto-3g --dmet-fragments size:2 --dmet-self-consistent",
  "test_advanced_correlation", "Knizia & Chan, Phys. Rev. Lett. 109, 186404 (2012); J. Chem. Theory Comput. 9, "
  "1428 (2013); Wouters et al., J. Chem. Theory Comput. 12, 2706 (2016)",
  "one fragment = FCI to 1e-9; H8/STO-3G with 2-atom fragments: one-shot 8.8/12.2/5.4 mEh from FCI, "
  "self-consistent -2.9/-5.3/-2.0 mEh at 1.0/1.5/2.0 A (fragment densities matched to 1e-5); closed shell")
e("correlation", "Local active space (LAS) and DMET with CC/DMRG solvers", "absent", "E0")
e("correlation", "Automatic active-space selection", "partial", "E3",
  f"{S} --method rhf --basis cc-pvdz --correlation casscf --cas 4,4 --cas-guess auto", "test_cas_starts_dmrg",
  "", "the size is given; the start (SCF and MP2/UHF natural orbitals, lowest kept) reaches the global CASSCF "
  "minimum found by PySCF from random starts (water/STO-3G (4,4), several stationary points); no "
  "entanglement-based selection of the orbitals")
e("correlation", "Phaseless AFQMC (RHF/UHF trial) with blocking error bars", "delegated", "E3",
  "catrina-methods afqmc lih.xyz --basis sto-3g --afqmc-blocks 100", "test_advanced_correlation",
  "Zhang & Krakauer, Phys. Rev. Lett. 90, 136401 (2003); Malone et al., J. Chem. Theory Comput. 19, 109 (2023)",
  "ipie (optional); LiH/STO-3G within the statistical error of FCI; water/6-31G 2-4 mEh below FCI at "
  "dt = 0.002-0.005 (phaseless and timestep bias, reported, not corrected); no multideterminant trial")
e("correlation", "Initiator FCIQMC (integer walkers, shift and projected energy)", "native", "E3",
  "catrina-methods fciqmc mol.xyz --basis sto-3g --fciqmc-initiator 0", "test_qmc",
  "Booth, Thom & Alavi, J. Chem. Phys. 131, 054106 (2009); Cleland, Booth & Alavi, J. Chem. Phys. 132, 041103 (2010)",
  "every H element = PySCF FCI to 1e-12; water/STO-3G, n_add 0: FCI within the error bar (3 seeds, 4e-5 Eh); "
  "water/6-31G frozen core, n_add 3, 57k walkers: -0.10 +- 0.08 mEh from FCI; dense walker store (<= 1.5e8 dets)")
e("correlation", "VMC and fixed-node DMC (Slater-Jastrow, tau -> 0)", "native", "E3",
  "catrina-methods dmc he.xyz --basis cc-pvtz", "test_qmc",
  "Reynolds, Ceperley, Alder & Lester, J. Chem. Phys. 77, 5593 (1982); Umrigar, Nightingale & Runge, J. Chem. "
  "Phys. 99, 2865 (1993)",
  "nodeless: He -2.90283(69) vs exact -2.903724, H2 -1.17347(87) vs -1.174476; Be (HF nodes) -14.6522(29) vs "
  "fixed-node literature -14.657; all-electron moves (large timestep error, extrapolated); no pseudopotentials, "
  "no multideterminant trial, no wave-function optimization beyond a variance grid")
e("correlation", "RMC, stochastic CC, multideterminant and backflow QMC", "absent", "E0",
  note="QMCPACK (NCSA open source) and CHAMP are open-source references")
e("correlation", "Orbital-optimized DOCI (seniority-zero geminals, Newton orbital steps)", "native", "E3",
  "catrina-methods oo-doci h2.xyz --basis 6-31g", "test_geminals",
  "Limacher et al., J. Chem. Theory Comput. 9, 1394 (2013); Loewdin & Shull, Phys. Rev. 101, 1730 (1956)",
  "two electrons: = FCI (PySCF) to 1e-11 Eh (H2, cc-pVDZ and 6-31G**); analytic orbital gradient = finite "
  "differences of the energy; the Newton step uses a finite-difference Hessian (cost grows as the square of the "
  "number of orbital rotations: small molecules); closed shells, nonrelativistic; no OO-pCCD (DOCI is the "
  "variational counterpart)")
e("relativity", "Kramers-paired spinor geminals: two-component (X2C-1e) spinor DOCI with spin-orbit coupling", "native", "E3",
  "catrina-methods spinor-doci he.xyz --basis cc-pvdz --optimize-orbitals", "test_geminals",
  "Bytautas, Henderson, Jimenez-Hoyos, Ellis & Scuseria, J. Chem. Phys. 135, 044119 (2011), doi:10.1063/1.3613706 (DOCI, seniority zero). Related, not implemented here: Li, Shao & Liu, J. Chem. Phys. 136, 144117 (2012), doi:10.1063/1.3702631 (relativistic coalescence conditions for explicitly correlated methods)",
  "two electrons in the natural spinors: = exact two-component FCI to 1e-13 Eh (He, Ne8+); nonrelativistic "
  "Hamiltonian: = spatial DOCI to 1e-14 Eh (H6, three pairs); Kramers-restricted orbital optimization "
  "(--optimize-orbitals: BFGS on the generators [[A, B], [-B*, A*]], analytic gradient = finite differences): He = "
  "2c FCI to 1e-9 Eh, LiH/6-31G = spatial OO-DOCI on spin-free X2C to 2.4e-9 Eh; no four-component geminals, "
  "no relativistic F12")
e("correlation", "Geminals beyond AP1roG (AGP, APSG); NOFT; density-matrix functionals", "absent", "E0",
  note="AP1roG/pCCD and DOCI are in catrina-methods pccd; OO-DOCI and Kramers-paired spinor DOCI in oo-doci and spinor-doci")
e("correlation", "Multiconfiguration pair-density functional theory (MC-PDFT)", "delegated", "E2",
  "catrina-methods mcpdft mol.xyz --cas 2,2", "test_methods_extra",
  "Li Manni et al., J. Chem. Theory Comput. 10, 3669 (2014)",
  "H2 at 6 A: tPBE/CAS(2,2) = 2 E(H, PBE) within 5 mEh where restricted PBE fails")
e("correlation", "Direct RPA correlation energy", "delegated", "E2", "catrina-methods rpa mol.xyz", "test_methods_extra", "",
  "PySCF (density fitting, frequency integration) = CATRINA's plasmon formula with exact integrals to 2e-4 Eh")
e("correlation", "G0W0 and evGW quasiparticle energies", "delegated", "E2", "catrina-methods gw mol.xyz", "test_methods_extra",
  "Hedin, Phys. Rev. 139, A796 (1965)", "water: the GW IE is closer to the experimental 12.62 eV than Koopmans")
e("correlation", "Fully self-consistent and quasiparticle self-consistent GW (scGW, qsGW)", "absent", "E0")
e("correlation", "GW-BSE excitations (BSE@G0W0)", "delegated", "E2", "catrina-methods bse mol.xyz", "test_gw_bse", "",
  "exact limit: with W = v and HF energies PySCF's BSE solver = DF-TDHF to 1e-8 eV; the task crashed on the PySCF "
  "2.15 API before (found by its first test); no comparison with a published BSE benchmark yet; no self-consistent GW")
e("correlation", "ADC(2), ADC(2)-X, ADC(3): IP, EA, EE, CVS-IP", "delegated", "E2", "catrina-methods adc mol.xyz --type ip",
  "test_methods_extra", "Schirmer, Phys. Rev. A 26, 2395 (1982)",
  "water: ADC(2) < EOM-IP-CCSD < ADC(3), the known bracketing")
e("correlation", "AGF2 (auxiliary second-order Green's function)", "delegated", "E2", "catrina-methods agf2 mol.xyz",
  "test_methods_extra", "Backhouse, Nusspickel & Booth, J. Chem. Theory Comput. 16, 1090 (2020)",
  "IP within 0.5 eV of EOM-IP-CCSD")
e("correlation", "Particle-particle RPA (correlation, double ionization/addition, excitations from N-2)", "native",
  "E3", "catrina-methods pprpa mol.xyz --check", "test_pprpa",
  "van Aggelen, Yang & Yang, Phys. Rev. A 88, 030501 (2013); Peng et al., J. Chem. Phys. 139, 104112 (2013)",
  "E_c = ladder CCD (solved independently) to 1e-10 Eh for H2O and N2; two electrons from the bare nuclei = FCI; "
  "large closed shells through PySCF's spin-adapted DF pp-RPA, = CATRINA's exact route to 2e-6 Eh")
e("correlation", "RPA + SOSEX (ring CCD)", "native", "E3", "catrina-methods sosex mol.xyz", "test_sosex",
  "Gruneis, Marsman, Harl, Schimka & Kresse, J. Chem. Phys. 131, 154115 (2009)",
  "ring-CCD dRPA = plasmon formula to 1e-12; RPA+SOSEX = 0 for the H atom; second-order limit = MP2")
e("correlation", "Second Born self-energy (GF2) beyond AGF2", "absent", "E0", note="AGF2 (catrina-methods agf2) is available")
e("correlation", "Dynamical mean-field theory", "absent", "E0")
e("correlation", "Static/dynamic correlation diagnostics (T1, D1, D2, NOON)", "native", "E2",
  f"{C} ccsd", "test_manybody", "Lee & Taylor, Int. J. Quantum Chem. 36, 199 (1989); "
  "Janssen & Nielsen, Chem. Phys. Lett. 290, 423 (1998)", "catrina.correlation_diagnostics")
e("correlation", "Relativistic correlation (2c, 4c no-pair)", "native", "E3",
  "catrina-scf h2.xyz --method dhf --basis cc-pvdz --correlation ccsd(t)", "test_ccsd,test_mcscf2c,test_correlation_matrix",
  "Visscher, Lee & Dyall, J. Chem. Phys. 105, 8769 (1996)",
  "method x Hamiltonian matrix (tools/correlation_matrix.py): 33 methods on rhf/uhf (nr, sfX2C, DKH2, ZORA), ghf "
  "(X2C, ZORA-SO) and 4c DHF; every method that is exact for two electrons equals FCI within 1e-9 Eh in all 125 "
  "such cells; the matrix is the generated table of the manual")

# ---------------------------------------------------------------------------------------------------- 2.3 relativity
e("relativity", "Nonrelativistic Schroedinger", "native", "E3", f"{S} --method rhf --hamiltonian nr", "test_scf_native")
e("relativity", "First-order Pauli corrections (mass-velocity, Darwin)", "native", "E3",
  f"{S} --method rhf --pauli", "test_zora_pauli", "Cowan & Griffin, J. Opt. Soc. Am. 66, 1010 (1976)")
e("relativity", "Breit-Pauli spin-orbit mean field (SOMF, perturbative)", "native", "E3",
  "catrina-methods finestructure cl.xyz --basis unc-cc-pvtz", "test_soc",
  "Hess, Marian, Wahlgren & Gropen, CPL 251, 365 (1996); Neese, J. Chem. Phys. 122, 034107 (2005)",
  "H 2p zeta = alpha^2/48 within 1 %; = PyBlock2's assembly to 1e-12; 2P splittings B 14.3, F 409, Cl 843 cm-1 "
  "(exp. 15.3, 404, 882); Al 93 (exp. 112)")
e("relativity", "Douglas-Kroll-Hess DKH1-DKH5 (scalar)", "native", "E3", f"{S} --method rhf --hamiltonian dkh2",
  "test_dkh_orders,test_hamiltonians", "Reiher & Wolf, J. Chem. Phys. 121, 2037 (2004)")
e("relativity", "ZORA scalar and spin-orbit", "native", "E3", f"{S} --method ghf --hamiltonian zora-so",
  "test_zora_pauli", "van Lenthe, Baerends & Snijders, J. Chem. Phys. 99, 4597 (1993)")
e("relativity", "Spin-free X2C-1e", "native", "E3", f"{S} --method rhf --hamiltonian sfx2c1e", "test_scf_native",
  "Dyall, J. Chem. Phys. 106, 9618 (1997); Liu & Peng, J. Chem. Phys. 131, 031104 (2009)")
e("relativity", "X2C-1e with spin-orbit", "native", "E3", f"{S} --method ghf --hamiltonian x2c1e",
  "test_scf_native,test_picture_change", "Ilias & Saue, J. Chem. Phys. 126, 064102 (2007)")
e("relativity", "amfX2C and eamfX2C: two-electron scalar and spin-orbit picture-change corrections from atomic 4c densities", "native", "E3",
  "catrina-methods amfx2c ar.xyz --basis cc-pvdz --check", "test_amfx2c",
  "Knecht, Repisky, Jensen & Saue, J. Chem. Phys. 157, 114106 (2022)",
  "Ar/cc-pVDZ: E - E(4c DHF) = -6.8e-5 Eh and occupied spinor energies within 1.9e-5 Eh (X2C-1e: +5.0e-2 and 3.7e-2); "
  "Kr: -1.8e-3 / 3.7e-4 (X2C-1e 0.48 / 0.33); HBr/unc-cc-pVDZ against CATRINA's own 4c DHF: -1.3e-3 Eh / "
  "1.9e-4 Eh (X2C-1e 0.44 / 0.30); spinor MP2/CISD/CCSD/CCSD(T) on the corrected Hamiltonian "
  "(--amf-correlation): Ar MP2 within 8e-5 Eh of CATRINA's 4c no-pair MP2 (X2C-1e 0.05); in catrina-scf's own GHF "
  "(--hamiltonian x2c1e --amfx2c eamf): Ar SCF equal to the standalone route within 1e-7 Eh and spinor MP2 "
  "-528.814456796 Eh in both. Twentieth round: the atomic average-of-configuration DHF runs on CATRINA's 4c "
  "engine (PySCF's DHF stalled at -2264 instead of -2788 Eh for Kr in decontracted x2c-SVPall), density-fitted "
  "4c J/K for large atoms, atomic densities cached on disk; AuH/x2c-SVPall eamfX2C 410 s (55 s cached; it had not "
  "finished in 15 min); fully decontracted AuH: eamfX2C -19038.1886, 4c DF-DHF -19038.1314, X2C-1e -19031.5619 Eh; "
  "used by nmr-x2c --nmr-amf and zfs")
e("relativity", "Screened-nucleus spin-orbit (SNSO)", "native", "E2", f"{S} --method ghf --hamiltonian x2c1e-snso",
  "test_decomposition", "Boettger, Phys. Rev. B 62, 7809 (2000)")
e("relativity", "BSS, IOTC", "absent", "E0", note="X2C is the exact-decoupling formulation CATRINA uses")
e("relativity", "Dirac-Coulomb", "native", "E3", f"{S} --method dhf --basis dyall-v2z", "test_scf_native")
e("relativity", "Dirac-Coulomb-Gaunt", "native", "E2", f"{S} --method dhf --basis dyall-v2z --interaction gaunt",
  "test_hamiltonians", "Gaunt, Proc. R. Soc. A 122, 513 (1929)")
e("relativity", "Dirac-Coulomb-Breit", "native", "E2", f"{S} --method dhf --basis dyall-v2z --interaction breit",
  "test_hamiltonians", "Breit, Phys. Rev. 34, 553 (1929)")
e("relativity", "Frequency-dependent (retarded) Breit", "absent", "E0")
e("relativity", "Effective QED: Uehling, Flambaum-Ginges self-energy, Wichmann-Kroll", "native", "E3",
  f"{S} --method dhf --basis dyall-v2z --qed", "test_qed",
  "Flambaum & Ginges, Phys. Rev. A 72, 052115 (2005); Uehling, Phys. Rev. 48, 55 (1935)")
e("relativity", "Finite nucleus: Gaussian and Fermi", "native", "E3", f"{S} --method dhf --nucleus fermi",
  "test_nuclear", "Visscher & Dyall, At. Data Nucl. Data Tables 67, 207 (1997)")
e("relativity", "Nuclear recoil (normal and specific mass shifts)", "native", "E3", f"{S} --method rhf --recoil",
  "test_recoil", "Shabaev, Phys. Rev. A 57, 59 (1998)")
e("relativity", "Nuclear polarization", "absent", "E0")
e("relativity", "Picture-change corrections of operators and densities", "native", "E3", "",
  "test_picture_change", "Kello & Sadlej, Int. J. Quantum Chem. 68, 159 (1998)")
e("relativity", "Superheavy elements Z = 119-172", "native", "E3", f"{S} --method dhf", "test_superheavy_dirac",
  "Pyykko, Phys. Chem. Chem. Phys. 13, 161 (2011)")
e("relativity", "Factorial decomposition of relativistic effects (SR, SO1, SO2, 4c, Gaunt, Breit)", "native", "E2",
  "", "test_decomposition", "", "closure: the steps add up to P(DCB) - P(NR) exactly")
e("relativity", "Spin-orbit in correlated and excited states", "native", "E3",
  f"{S} --method ghf --hamiltonian x2c1e --excited 5", "test_response,test_mcscf2c")
e("relativity", "Spin-orbit in NMR shielding (four-component DHF, all orders)", "delegated", "E3",
  "catrina-scf hf.xyz --method dhf --basis cc-pvdz --nmr", "test_nmr4c", "Komorovsky et al., J. Chem. Phys. 128, 104101 (2008); Cheng, Xiao & Liu, J. Chem. Phys. 130, 144102 (2009); "
  "Szmytkowski & Stefanska, arXiv:1102.1811 (exact Dirac one-electron shielding)",
  "see 'Relativistic NMR shielding': spin-orbit is part of the 4c Hamiltonian (DHF and DKS); X2C-1e spin-orbit NMR by finite fields; ZORA spin-orbit NMR absent")
e("relativity", "Interfaces to DIRAC and ReSpect", "absent", "E0",
  note="candidate for independent comparisons; ORCA/Gaussian are reachable through catrina-external")

# ---------------------------------------------------------------------------------------------------- 2.4 basis
e("basis", "Gaussian bases of the Basis Set Exchange (Pople, cc, def2, ANO, Dyall, x2c, -DK), offline", "native",
  "E2", f"{S} --method rhf --basis cc-pvtz", "test_basis_registry",
  "Pritchard, Altarawy, Didier, Gibson & Windus, J. Chem. Inf. Model. 59, 4814 (2019)")
e("basis", "Decontracted bases, kinetic balance (RKB) of contracted bases", "native", "E2",
  f"{S} --method dhf --basis dyall-v2z --dhf-kinetic-balance uncontract", "test_dirac_kinetic_balance",
  "Stanton & Havriliak, J. Chem. Phys. 81, 1910 (1984)")
e("basis", "User bases (ORCA newgto, NWChem, Gaussian files)", "native", "E2", "", "test_inputfile")
e("basis", "GIAO (London orbitals)", "native", "E3", f"{S} --method rhf --nmr", "test_nmr,test_currents",
  "London, J. Phys. Radium 8, 397 (1937); Wolinski, Hinton & Pulay, J. Am. Chem. Soc. 112, 8251 (1990)")
e("basis", "Auxiliary bases for RI/DF", "delegated", "E3", f"{S} --method rhf --eri df", "test_scf_native",
  "Weigend, Phys. Chem. Chem. Phys. 8, 1057 (2006)", "PySCF auxiliary-basis generator; own DF tensors")
e("basis", "Complete-basis-set extrapolation (X^-3, power, Karton-Martin, Feller)", "native", "E3",
  "catrina-cbs mol.xyz --family cc-pV{X}Z --cardinals 3,4", "test_cbs_counterpoise",
  "Helgaker, Klopper, Koch & Noga, J. Chem. Phys. 106, 9639 (1997); Karton & Martin, Theor. Chem. Acc. 115, 330 "
  "(2006); Feller, J. Chem. Phys. 96, 6104 (1992)", "He full CI: the exact correlation energy recovered to 0.03 mEh")
e("basis", "Counterpoise correction of BSSE (Boys-Bernardi)", "native", "E2",
  "catrina-cp dimer.xyz --fragments 1-3,4-6 --basis aug-cc-pvdz", "test_cbs_counterpoise",
  "Boys & Bernardi, Mol. Phys. 19, 553 (1970)", "rhf/uhf/rks/uks, nr or sfx2c1e, MP2/CCSD/CCSD(T) with frozen "
  "core (PySCF); BSSE > 0 and vanishing with the basis checked")
e("basis", "Slater-type orbitals, numerical atomic orbitals", "absent", "E0")
e("basis", "Plane waves, wavelets, finite elements, real-space grids", "absent", "E0",
  note="belong to periodic codes (Quantum ESPRESSO, CP2K) and multiresolution codes (MADNESS)")
e("basis", "Explicitly correlated (F12) bases", "native", "E3", f"{S} --basis cc-pvtz-f12 --correlation mp2-f12",
  "test_f12", "Peterson, Adler & Werner, J. Chem. Phys. 128, 084102 (2008)",
  "cc-pVXZ-F12 with their OptRI sets (Yousaf & Peterson 2008) for the CABS")

# ---------------------------------------------------------------------------------------------------- 2.5 spectroscopy
e("spectroscopy", "IR: harmonic frequencies, normal modes, intensities", "native", "E2",
  f"{S} --method rhf --frequencies", "test_hamiltonians,test_ts", "Wilson, Decius & Cross, Molecular Vibrations (1955)",
  "finite differences at any level")
e("spectroscopy", "Raman activities", "native", "E2", f"{S} --method rhf --frequencies --raman", "test_properties",
  "Placzek, in Handbuch der Radiologie (1934)")
e("spectroscopy", "UV-Vis: TDHF/TDDFT (RPA, TDA), singlets/triplets, spin-orbit", "native", "E3",
  f"{S} --method rks --xc pbe0 --excited 10", "test_tddft,test_response",
  "Casida, in Recent Advances in Density Functional Methods (1995)")
e("spectroscopy", "Fluorescence (excited-state minimum, emission, Stokes shift, radiative rate); T1 emission energy",
  "native", "E3", "catrina-methods emission mol.xyz --method rks --xc pbe0", "test_excited",
  "Furche & Ahlrichs, J. Chem. Phys. 117, 7433 (2002); Hilborn, Am. J. Phys. 50, 982 (1982)",
  "analytic TDDFT/TDA gradients = finite differences to 1e-6; w_em <= w_ad <= w_abs; Einstein A of H 2p->1s = NIST")
e("spectroscopy", "Phosphorescence rates (SOMF couplings, TDA states, first-order perturbation; SO-CIS check)", "native", "E3",
  "catrina-methods phosphorescence mol.xyz --method rks --xc pbe0", "test_soc",
  "Vahtras, Agren, Jorgensen, Jensen, Helgaker & Olsen, J. Chem. Phys. 97, 9178 (1992)",
  "both paths checked against exact spin-orbit CIS in spin-orbital determinants (H2CO 119.2 vs 119.0 s-1, H2CS "
  "1579 vs 1569 s-1); Mg 3P1 -> 1S0: 121 s-1 (PBE0 TDA) against ~220 s-1 measured; vibronic (Herzberg-Teller) "
  "intensity, which dominates many organic emitters, is not included")
e("spectroscopy", "NMR shielding (GIAO), NICS", "native", "E3", f"{S} --method rhf --nmr", "test_nmr",
  "Ditchfield, Mol. Phys. 27, 789 (1974)", "nonrelativistic closed shell")
e("spectroscopy", "Orbital NMR shielding of open shells (UHF/UKS, GIAO)", "native", "E3",
  f"{S} --method uhf --multiplicity 2 --nmr", "test_nmr_open_shell", "Rinkevicius, Vaara, Telyatnyk & Vahtras, "
  "J. Chem. Phys. 118, 2550 (2003)",
  "= PySCF UHF/UKS NMR (NH2, after correcting its response for n_alpha != n_beta) to 1e-3 ppm; closed shell as "
  "UHF = RHF (1e-8). Orbital part only: contact and pseudocontact (pNMR) shifts are absent")
e("spectroscopy", "Frequency-dependent magnetizability (TDHF/RPA, common gauge)", "native", "E3",
  "catrina-methods magnetizability mol.xyz --basis 6-31g* --omegas 0,0.1", "test_magresp",
  "Helgaker, Jaszunski & Ruud, Chem. Rev. 99, 293 (1999)",
  "omega = 0 = pyscf.prop.magnetizability (common gauge) to 2e-11 au; direct solution = sum over all RPA states "
  "(1e-15); poles = TDHF excitation energies (1e-13); RHF only, no GIAO at finite frequency")
e("spectroscopy", "Zero-field splitting of any S >= 1 with spin-orbit coupling to all orders: X2C spinor CASCI "
  "(X2C-1e + eamfX2C two-electron spin-orbit) plus the ROHF spin-spin term", "native", "E2",
  "catrina-methods zfs o2.xyz --basis cc-pvdz --multiplicity 3", "test_zfs_x2c",
  "Knecht, Repisky, Jensen & Saue, J. Chem. Phys. 157, 114106 (2022); X2C CASSCF of the chalcogen dimers, "
  "arXiv:2602.24236 (2026); Vahtras et al. (O2 spin-spin 1.455 cm-1); van Wuellen, J. Phys. Chem. A 113, 11535 (2009)",
  "catrina.zfs_x2c: sfX2C ROHF orbitals, active = open shells + 3 closed + 1 virtual spatial orbitals as spinors, "
  "2S+1 lowest roots, D and E from the levels and <S_a S_b>. Splitting (cm-1), X2C-1e -> eamfX2C, against "
  "experiment: O2/cc-pVDZ 5.16 -> 2.73 (+ spin-spin 1.51 = 4.23; exp 3.96), S2 26.1 -> 18.6 (23.5), Se2 533 -> 459 "
  "(510), Te2 1975 -> 1831 (1975), x2c-SVPall; the two-electron term removes 47 % for O2 (X2C CASSCF: 48 %). "
  "Orbitals not optimized (CASCI), double-zeta bases. The mean-field route (--zfs-soc meanfield: magnetic "
  "anisotropy of pinned KU X2C states) gives about half of D for 3Sigma- states (a single determinant cannot mix "
  "the 0+ component with 1Sigma+)")
e("spectroscopy", "Paramagnetic NMR shielding (orbital + contact + pseudocontact, ZFS for S > 1/2)", "native", "E3",
  f"{S} --method uhf --multiplicity 2 --pnmr 2", "test_pnmr",
  "Van den Heuvel & Soncini, J. Chem. Phys. 138, 054113 (2013); Vaara, Rouf & Mares, J. Chem. Theory Comput. 11, "
  "4840 (2015)",
  "sigma = -(mu_B/g_N mu_N) g Z A equals d2F/dB dI of the spin Hamiltonian to 1e-7 (S = 1/2 ... 5/2 with ZFS); "
  "UHF/UKS: orbital GIAO + PySCF g (n_alpha != n_beta fixed) and A, ZFS spin-spin; DHF: 4c g and A of the same "
  "Kramers doublet (H atom: isotropic, pseudocontact = the missing QED g anomaly only), no 4c orbital part")
e("spectroscopy", "NMR spin-spin couplings", "delegated", "E3", f"{S} --method rhf --ssc all", "test_spin_spin",
  "Helgaker, Jaszunski & Ruud, Chem. Rev. 99, 293 (1999)",
  "PySCF-properties; the Fermi-contact term = finite-field UHF second derivative (5e-5); PSO, DSO and SD only "
  "through the library")
e("spectroscopy", "Relativistic NMR shielding: four-component DHF, restricted magnetic balance, London orbitals",
  "delegated", "E3", "catrina-scf hf.xyz --method dhf --basis cc-pvdz --nmr", "test_nmr4c", "Komorovsky et al., J. Chem. Phys. 128, 104101 (2008); Cheng, Xiao & Liu, J. Chem. Phys. 130, 144102 (2009); "
  "Szmytkowski & Stefanska, arXiv:1102.1811 (exact Dirac one-electron shielding)",
  "PySCF's RMB/GIAO response on CATRINA's DHF state (its Fock operator checked); exact Dirac one-electron "
  "shielding to 2e-5 (Z = 1, 10) and 2e-4 (Z = 50); 1/c^2 approach to the nonrelativistic GIAO tensor; "
  "translation invariance. Closed shells, Dirac-Coulomb only; DKS: see the next entry")
e("spectroscopy", "Four-component DKS NMR shielding (London orbitals, RMB, XC basis terms, multicollinear kernel)",
  "native", "E2", "catrina-scf hf.xyz --method dks --xc pbe --basis 6-31g --nmr", "test_nmr4c_dks",
  "Komorovsky, Repisky, Malkina, Malkin, Malkin Ondik & Kaupp, J. Chem. Phys. 128, 104101 (2008); Pu, Li, Zhang, "
  "Jiang, Gao, Xiao, Sun, Zhang & Shao, Phys. Rev. Research 5, 013036 (2023), doi:10.1103/PhysRevResearch.5.013036 "
  "(multicollinear kernel; package mcfun >= 0.3)",
  "DHF limit = pyscf.prop.nmr.dhf to 1e-12 ppm; LDA and PBE -> nonrelativistic GIAO RKS as 1/c^2 (HF/6-31G: 1.59 "
  "-> 0.030 -> 2.7e-4 ppm); translation invariance 1.4e-7 ppm; Ne isotropic; grid conventions of the London and "
  "magnetic-balance basis derivatives = libcint integrals to 1e-10. No independent 4c DKS program to compare "
  "with here (DIRAC, open source, is on gitlab.com, not reachable), hence E2; no range-separated hybrids")
e("spectroscopy", "Two-component (X2C-1e) NMR shielding by finite fields with field-dependent decoupling, London spinors", "native",
  "E2", "catrina-methods nmr-x2c hcl.xyz --basis 6-31g --nmr-atoms 1", "test_nmr_x2c_london",
  "Cheng, Xiao & Liu, J. Chem. Phys. 131, 244113 (2009)",
  "one electron = 4c and = PySCF analytic 4c to 3e-3 ppm; many electrons = 4c DHF to 0.009 (F) / 0.05 ppm (Cl) at "
  "c = 1e3, difference ~ 1/c^2; true c: 94-130 % of the 4c relativistic shift (no 2e spin-orbit). London spinors "
  "(nineteenth round, default): GIAO-RMB one-electron matrices decoupled at every field, the field in the two-electron "
  "integrals (int2e_g1_spinor, all four contractions, integral-direct); origin-independent to 1e-5 ppm; HF/6-31G F "
  "377.02/483.11 vs 4c GIAO 376.58/483.18; AuH/x2c-SVPall H 103.75/46.57 ppm in 2.1 h on 2 cores; optional amf/eamf. "
  "Twentieth round: MP2 at finite field (--mp2; field-dependent spinors, linearized London integrals in the "
  "amplitudes): HF/6-31G F zz at c = 1000 482.4204 vs NR London MP2 482.4196 ppm (482.5994 at the true c); "
  "density-fitted London two-electron term (HCl/cc-pVTZ 3x faster, 1e-4 ppm); doublets: KU states polarized along "
  "x, y, z with the magnetization pinned, orbital + Curie terms, g and A, at HF or MP2: H atom g = Breit's value, "
  "A 1330.09 MHz (4c 1330.0); NH2/STO-3G orbital 17.39, Curie 3095.7 ppm, A -116.90 MHz (4c DHF 17.41, 3095.1, "
  "-116.92); MP2/HF hyperfine ratio = NR UMP2 spin-density ratio (0.71670) at c = 1000; X2C-1e overestimates g "
  "shifts (NH2 g_yy 2.00644, eamf 2.00534, 4c 2.00391): the field-dependent two-electron picture change is missing")
e("spectroscopy", "Four-component NMR shielding with the Gaunt interaction (native UKB Dirac-Hartree-Fock, atoms)", "native", "E3",
  "catrina-methods nmr4c-native ne.xyz --basis unc-cc-pvtz --atom 1 --gaunt", "test_dirac_ukb",
  "Komorovsky et al., J. Chem. Phys. 128, 104101 (2008); Cheng, Xiao & Liu, J. Chem. Phys. 130, 144102 (2009)",
  "native 4c DHF in a scalar basis (catrina.dirac_ukb): restricted to RKB it equals PySCF's DHF to 1e-9 Eh "
  "(Dirac-Coulomb and -Gaunt) and its analytic common-gauge RKB shielding (755.634 vs 755.632 ppm, Ne/cc-pVDZ; "
  "Gaunt +0.0501 ppm both ways); with unrestricted kinetic balance (Cartesian l+-1 small shells, which contain "
  "sigma.p chi and the common-gauge magnetic balance) Ne Dirac-Coulomb 557.79 / 557.96 ppm (unc-cc-pVDZ/TZ) "
  "against PySCF GIAO/RMB 558.13 / 558.30; Gaunt correction +0.134 / +0.147 ppm, converging (the RKB correction "
  "oscillates, +0.05 / -0.27); atoms: common gauge at the nucleus (exact for them); molecules: see the London-"
  "orbital entry below")
e("spectroscopy", "Four-component NMR shielding of molecules with London orbitals, Dirac-Coulomb and Dirac-Coulomb-Gaunt (native UKB)", "native", "E3",
  "catrina-methods nmr4c-native hf.xyz --basis 6-31g --atom 1 --gaunt", "test_dirac_london",
  "London, J. Phys. Radium 8, 397 (1937); Komorovsky et al., J. Chem. Phys. 128, 104101 (2008); Cheng, Xiao & Liu, "
  "J. Chem. Phys. 130, 144102 (2009)",
  "catrina.dirac_london: London phases on every large and small function, analytic field gradient (Pulay-type "
  "terms: r-weighted one-electron integrals from a raised Cartesian basis, exact to 2e-16; two-electron terms from "
  "libcint int2e_ig1 over the Coulomb and Gaunt classes) and moment derivative by Richardson-extrapolated central "
  "differences. RKB + London = PySCF's GIAO DHF shielding: HF/6-31G F 559.2831 / 641.7403 ppm (xx / zz), H 20.5540 / "
  "43.2198 against 559.2831 / 641.7403 and 20.5541 / 43.2198; translating the molecule changes sigma by 1e-4 ppm "
  "(common gauge: ~100 ppm); UKB Dirac-Coulomb F 372.83 / 479.41 (PySCF GIAO/RMB 376.58 / 483.18: a different small "
  "space); Gaunt correction F -0.074 / +0.067, H -0.030 / +0.002 ppm. Closed shells; cost ~10 min per nucleus "
  "with Gaunt for HF/6-31G (two cores)")
e("spectroscopy", "Relativistic correlated NMR shielding: four-component Dirac-Coulomb(-Gaunt) HF and no-pair MP2 with London orbitals on every large and small function", "native", "E2",
  "catrina-methods nmr-london hcl.xyz --basis sto-3g --atom 1 --mp2 --four-component", "test_dirac_london_fd",
  "London, J. Phys. Radium 8, 397 (1937); Olejniczak, Bast & Saue, J. Chem. Phys. 136, 014108 (2012) (UKB); "
  "Visscher et al., J. Comput. Chem. 20, 1262 (1999)",
  "catrina.dirac_london_fd: d2E/dB dm by finite fields of complex 4c HF and no-pair MP2 energies, London derivative "
  "integrals of catrina.dirac_london linearized in B; generic complex two-electron Fock = DiracUKB.veff to 1e-13 "
  "(Coulomb, Gaunt); finite-B derivative = analytic London gradient (error O(b^2), 1e-4 at b = 4e-3); HF = analytic-B "
  "UKB result; H2 (Z = 1) MP2 shift = non-relativistic London MP2 to 2e-4 ppm. HF/6-31G DC: sigma_iso(F) 408.35 (HF), "
  "420.37 (MP2) vs NR 411.16, 423.27; sigma_iso(H) 30.76, 30.82 vs 30.59, 30.71. Integrals in memory: small "
  "molecules (HCl/STO-3G yes, HBr/STO-3G no); small bases do not converge relativistic corrections. Doublets "
  "(eighteenth round): sigma_orb from KU DHF states magnetized along each axis with the magnetization pinned "
  "(unpinned, the fields rotate the free KU magnetization: -334468 ppm), Curie term from three polarized KU states, "
  "g and A from the same first derivatives; H atom g = 1.9999636 (Breit 1.9999645), A = 1330.0 MHz (UHF 1331.6); "
  "NH2/STO-3G H: orbital 17.41 (NR UHF 17.46), Curie 3095.1 (NR with g = 2: 3097.9), A_iso -116.92 (-117.09) MHz; "
  "PH2/STO-3G H: 29.95 (30.19), 2942.5 (2934.8), -110.99 (-110.93) MHz, g 1.99995, 2.01078, 2.00202; "
  "HF level, Kramers doublets only (no zero-field splitting)")
e("spectroscopy", "NMR shielding with London orbitals at the MP2 level (closed shells) and UHF/UMP2 orbital shielding with the Curie term of doublets (pNMR)", "native", "E3",
  "catrina-methods nmr-london hf.xyz --basis cc-pvtz --atom 1 --mp2", "test_nmr_london_fd",
  "London, J. Phys. Radium 8, 397 (1937); Moon & Patchkovskii, in Calculation of NMR and EPR Parameters (Wiley-VCH, "
  "2004), ch. 20",
  "catrina.nmr_london_fd: d2E/dB dm by central finite differences of complex SCF/MP2 energies with London integrals "
  "linearized in B (first B derivative exact); HF = PySCF analytic GIAO to 1e-3 ppm (HF/6-31G F 375.2337 / 483.0021 "
  "vs 375.2327 / 483.0021); complex RHF-MP2 and UHF energies = independent GHF spin-orbital references to 1e-9 Eh; "
  "translation invariance 3e-4 ppm; HF molecule (r 0.917 A, aug-cc-pVTZ, fc) sigma_iso F: HF 414.02, MP2 425.08; "
  "H: 28.38, 28.97 ppm; H2O = PySCF GIAO (equal atoms: a shared-coefficient bug of raised_basis, fixed in the "
  "sixteenth round, had spoiled every London result for molecules with two equal atoms). PySCF's UHF NMR crashes for open shells, and a repaired copy disagrees with GHF finite "
  "differences, so it is not used. Non-relativistic; integrals in memory (about 80 basis functions)")
e("spectroscopy", "Relativistic spin-spin couplings, Breit (retarded) NMR, correlated relativistic NMR",
  "absent", "E0",
  note="ReSpect and DIRAC are the references; Gaunt NMR of atoms and molecules (London orbitals) is native "
       "(catrina.dirac_ukb, catrina.dirac_london)")
e("spectroscopy", "EPR g tensor (four-component Kramers doublets)", "native", "E3",
  f"{S} --method dhf --multiplicity 2 --gtensor", "test_epr", "Breit, Nature 122, 649 (1928) (exact Dirac g of H-like ions)")
e("spectroscopy", "EPR hyperfine A tensor (four-component)", "native", "E3", f"{S} --method dhf --multiplicity 2 --hyperfine 1",
  "test_hyperfine", "Breit, Phys. Rev. 35, 1447 (1930)")
e("spectroscopy", "Zero-field splitting (spin-spin part)", "partial", "E2", "catrina-methods zfs mol.xyz --multiplicity 3 --method uhf",
  "test_methods_extra", "", "tensor symmetric and traceless, E = 0 for linear O2; the spin-orbit part of PySCF 2.15 "
  "is broken (undefined names) and is not used")
e("spectroscopy", "Moessbauer: quadrupole splitting (EFG)", "native", "E2", f"{S} --method dhf --efg",
  "test_properties", "", "isomer shift (contact density) absent")
e("spectroscopy", "Electronic circular dichroism (rotatory strengths, length and velocity forms)", "delegated", "E2",
  "catrina-methods ecd mol.xyz --nroots 10", "test_methods_extra", "Rosenfeld, Z. Phys. 52, 161 (1929)",
  "mirror images give opposite R; length and velocity forms agree with aug-cc-pVDZ")
e("spectroscopy", "VCD, ROA", "absent", "E0")
e("spectroscopy", "XPS core binding energies (Delta-SCF/MOM, CVS-ADC(2))", "delegated", "E3", "catrina-methods xps mol.xyz --atom 1",
  "test_methods_extra", "", "water O 1s within 1.5 eV of 539.9 eV")
e("spectroscopy", "XAS (CVS-TDA/TDDFT) and XES (core-hole ground-state-orbital model)", "native", "E3",
  "catrina-methods xas mol.xyz --method rks --xc bhandhlyp --atom 1", "test_xray",
  "Besley & Asmuruf, PCCP 12, 12024 (2010); Besley, Chem. Phys. Lett. 542, 42 (2012)",
  "CVS without separation = TDA to 1e-8; CVS core roots = full-TDA core roots within 0.05 eV; water XES lines "
  "within 1.5 eV of experiment; the absolute edge comes from spin-purified Delta-SCF (MOM): water O 1s -> 4a1 "
  "533.9 eV and -> 2b2 535.5 eV with B3LYP/sfX2C (exp. 534.0, 535.9); CVS-TDDFT alone is 13 eV low with PBE0")
e("spectroscopy", "PES: ionization energies (EOM-IP, delta-SCF)", "native", "E3", "", "test_eom_ip_ea")
e("spectroscopy", "EELS, THz", "absent", "E0")
e("spectroscopy", "Rotational constants", "native", "E3", f"{S} --method rhf --frequencies", "test_wavefunction_io",
  "", "isotopic masses (the average masses used before were 0.06 % off for CO); 12C16O B_e = 1.93128 cm-1 "
  "reproduced; equilibrium constants, not vibrationally averaged B0")
e("spectroscopy", "Magnetically induced current density (GIAO), plane integrals, 2D/3D maps", "native", "E2",
  f"{S} --method rhf --current-density", "test_currents",
  "Juselius, Sundholm & Gauss, J. Chem. Phys. 121, 3952 (2004)", "gauge-origin independence checked")
e("spectroscopy", "Current density of open shells (UHF) and its spin part", "partial", "E2",
  f"{S} --method uhf --current-density", "test_currents", "", "UHF current; separate spin-current maps absent")
e("spectroscopy", "Scalar-relativistic current density (sfX2C, DKH)", "native", "E2",
  f"{S} --method rhf --hamiltonian sfx2c1e --current-density", "test_currents")
e("spectroscopy", "Four-component induced current density (RMB, London spinors, spin-orbit to all orders)",
  "native", "E3", "catrina-scf bz.xyz --method dhf --basis sto-3g --current-density --ring-current 1,2@1,2,3,4,5,6",
  "test_nmr4c, test_nmr4c_dks", "Bast, Juselius & Saue, Chem. Phys. 356, 187 (2009); Sulzer, Olejniczak, Bast & Saue, Phys. Chem. "
  "Chem. Phys. 13, 20682 (2011)",
  "j = c psi^+ alpha psi from the first-order RMB/GIAO spinors (positive and negative energy); Biot-Savart of it "
  "= the 4c shielding tensor (1e-9 at fine grids; dia and para separately with a common origin); 1/c^2 limit = "
  "CATRINA's nonrelativistic current; translation invariant; benzene/STO-3G ring current 14.240 vs 14.245 nA/T "
  "nonrelativistic. Closed-shell DHF and DKS (DKS: Biot-Savart = the DKS shielding, test_nmr4c_dks; LDA/GGA/"
  "global hybrids with the multicollinear kernel)")
e("spectroscopy", "Current density of excited states, frequency-dependent J(omega), two-component current", "absent", "E0",
  note="research frontier; GIMIC/ReSpect are the references")

# ---------------------------------------------------------------------------------------------------- 2.6 topology
e("topology", "QTAIM: critical points, bond paths, basins, properties (four-component, X2C, NR)", "native", "E3",
  "catrina-engine mol.gbw", "test_aim_summary,test_integration_ladder,test_wfn_fields",
  "Bader, Atoms in Molecules (Oxford 1990)", "AIMAll-style summary; relativistic densities")
e("topology", "IQA (nonrelativistic)", "native", "E2", f"{S} --method rhf --iqa qtaim", "test_iqa",
  "Blanco, Martin Pendas & Francisco, J. Chem. Theory Comput. 1, 1096 (2005)")
e("topology", "Relativistic IQA: four-component Dirac-Hartree-Fock", "native", "E3", f"{S} --method dhf --iqa becke",
  "test_iqa_dirac", "Blanco, Martin Pendas & Francisco, JCTC 1, 1096 (2005) extended to the Dirac-Coulomb energy",
  "closure to the DHF energy within 1e-5 Eh (grid); one-electron, Coulomb and exchange sums = the SCF terms to "
  "1e-5; c -> inf: each atom's kinetic coupling + rest mass -> its Laplacian-form kinetic energy and the pair "
  "terms -> nonrelativistic IQA to 1e-7")
e("topology", "IQA of X2C/DKH/ZORA and Dirac-Kohn-Sham states", "absent", "E0",
  note="nonlocal one-electron operators (X2C/DKH); DKS needs an xc partition of the relativistic density")
e("topology", "ELF topology (attractors, basins, synaptic order)", "native", "E2", f"{S} --method rhf --elf-basins",
  "test_elf_topology", "Silvi & Savin, Nature 371, 683 (1994)")
e("topology", "LOL, NCI/RDG, IRI, IGMH, MEP", "native", "E2", "catrina-field cube mol_scf.molden --props lol,rdg,iri --spacing 0.3", "test_density_descriptors",
  "Johnson et al., J. Am. Chem. Soc. 132, 6498 (2010)")
e("topology", "Natural bond orbitals: Lewis structure, hybrids, E(2)", "native", "E3",
  "catrina-methods nbo mol.xyz --method rks --xc b3lyp --basis 6-31g*", "test_nbo",
  "Foster & Weinhold, JACS 102, 7211 (1980); Reed, Curtiss & Weinhold, Chem. Rev. 88, 899 (1988)",
  "orthonormal NBOs, occupancies sum to N; textbook Lewis structures (water 99.97 %, benzene 97.1 %); ethane "
  "anti sigma CH -> sigma* CH 2.2 and benzene pi -> pi* 20.3 kcal/mol (literature ~2.5 and ~20); NRT not included")
e("topology", "IAO/IBO", "native", "E3", f"{S} --method rhf --ibo", "test_orbital_analysis",
  "Knizia, J. Chem. Theory Comput. 9, 4834 (2013)")
e("topology", "AdNDP, ELI-D", "absent", "E0")
e("topology", "Laplacian of the density, source function, stress tensor", "native", "E2", "",
  "test_chemical_indices", "Bader & Gatti, Chem. Phys. Lett. 287, 233 (1998)")
e("topology", "Delocalization, multicenter and aromaticity indices (DI, MCI, Iring, PDI, HOMA)", "native", "E2",
  "catrina-scf benzene.xyz --method rhf --aromaticity 1,2,3,4,5,6", "test_chemical_indices",
  "Bultinck, Ponec & Van Damme, J. Phys. Org. Chem. 18, 706 (2005)")
e("topology", "Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network", "native", "E2",
  "catrina-ldm h2o_catrina_v1.0.0_artifacts --superatoms 2,3", "test_ldm",
  "Sumar, Ayers & Matta, Chem. Phys. Lett. 612, 190 (2014); Matta, Ayers & Cook, Electron Localization-Delocalization Matrices (Springer, 2024)",
  "from the LI/DI of any QTAIM state of the engine (NR, X2C, 4c DHF; correlated from the 2-RDM); closure "
  "sum_B zeta_AB = N(A) to 1e-6 e (water HF, N2 4c DHF/GCCSD/CASSCF); no independent LDM program run")
e("topology", "Charges: Mulliken, NPA, Hirshfeld, VDD, CHELPG, MSK, QTAIM", "native", "E3",
  f"{S} --method rhf --charges all", "test_charges", "Barrera & Anderson, J. Comput. Chem. 45, 1152 (2024)")
e("topology", "Loewdin charges (all Hamiltonians, 4c layout)", "native", "E3", f"{S} --method dhf --charges lowdin",
  "test_charges", "Loewdin, J. Chem. Phys. 18, 365 (1950)", "agrees with an independent scalar route")
e("topology", "CM5 charges (Hirshfeld mapped by Charge Model 5)", "native", "E3",
  "catrina-scf mol.xyz --method rks --xc b3lyp --charges cm5", "test_charges",
  "Marenich, Jerome, Cramer & Truhlar, J. Chem. Theory Comput. 8, 527 (2012)",
  "parameters checked against two independent implementations; charge dipoles of H2O, NH3, HF, H2CO, HCN closer "
  "to experiment than Hirshfeld's by more than a factor 2")
e("topology", "Iterative Hirshfeld (Hirshfeld-I) charges", "native", "E3", "catrina-scf ... --charges hirshfeld-i",
  "test_charges", "Bultinck, Van Alsenoy, Ayers & Carbo-Dorca, J. Chem. Phys. 126, 144111 (2007)",
  "fixed point independent of the starting promolecule to 1e-7; closer to CHELPG than Hirshfeld for H2O and OH-; "
  "pro-atoms are spherical RHF ions in the molecular basis")
e("topology", "Becke fuzzy-atom populations", "partial", "E2", "", "test_chemical_indices", "Becke, J. Chem. Phys. 88, 2547 (1988)",
  "Becke cells used for indices and IQA; not a --charges scheme")
e("topology", "Conceptual DFT: Fukui functions (condensed, on a grid)", "native", "E2", f"{S} --method rks --xc pbe0 --fukui",
  "test_density_descriptors", "Parr & Yang, J. Am. Chem. Soc. 106, 4049 (1984)")
e("topology", "Conceptual DFT: chemical potential, hardness, softness, electrophilicity, local softness", "native",
  "E2", f"{S} --method rks --xc pbe0 --fukui", "test_charges",
  "Parr & Yang (1989); Parr, Szentpaly & Liu, J. Am. Chem. Soc. 121, 1922 (1999)",
  "vertical I and A by delta-SCF with the same method and Hamiltonian; eta = I - A")
e("topology", "Conceptual DFT: dN_max, electrodonating/electroaccepting powers, nucleofugality, electrofugality",
  "native", "E2", f"{S} --method rks --xc pbe0 --fukui", "test_reactivity",
  "Gazquez, Cedillo & Vela, J. Phys. Chem. A 111, 1966 (2007); Ayers, Anderson, Rodriguez & Jawed, Phys. Chem. "
  "Chem. Phys. 7, 1918 (2005)", "identities w- - w+ = chi, dE_n - dE_e = 2 mu, omega = -mu dN_max/2 checked")
e("topology", "Conceptual DFT: dual descriptor, philicity, relative electro/nucleophilicity, Parr functions, "
  "frontier-orbital Fukui, Koopmans variants", "native", "E2", f"{S} --method rhf --fukui", "test_reactivity",
  "Morell, Grand & Toro-Labbe, J. Phys. Chem. A 109, 205 (2005); Chattaraj, Maiti & Sarkar, J. Phys. Chem. A 107, "
  "4973 (2003); Domingo, Perez & Saez, RSC Adv. 3, 1486 (2013)",
  "f+-, f0 and the Parr functions integrate to 1 and the dual descriptor to 0; carbonyl C electrophilic, O "
  "nucleophilic in all of them; Parr functions for collinear spin only")
e("topology", "Conceptual DFT: condensed linear response function, Fukui potential", "native", "E3",
  "catrina-methods chi mol.xyz", "test_reactivity",
  "Berkowitz & Parr, J. Chem. Phys. 88, 2554 (1988); Cohen, Ganduglia-Pirovano & Kudrnovsky, JCP 101, 8988 (1994)",
  "chi symmetric to 1e-7 and rows summing to zero without imposing either, negative semidefinite; v_f+ at O = "
  "Hellmann-Feynman derivative of E(N+1)-E(N) in Z_O to 1e-7")
e("topology", "Conceptual DFT: hardness kernel eta(r, r'), non-condensed response", "absent", "E0")
e("topology", "SAPT0 (all terms: elst10, exch10 S^inf and S^2, ind20,r, exch-ind20,r, delta HF, disp20, exch-disp20)",
  "native", "E3", "catrina-methods sapt dimer.xyz --fragment 1-3 --basis aug-cc-pvdz --frozen-core", "test_sapt",
  "Jeziorski, Moszynski & Szalewicz, Chem. Rev. 94, 1887 (1994); formulas of Psi4NumPy (BSD-3): Smith et al., "
  "J. Chem. Theory Comput. 14, 3504 (2018), doi:10.1021/acs.jctc.8b00286",
  "water dimer/aug-cc-pVDZ against Psi4 (DF, frozen core), mEh: elst -13.3757 (-13.3754), exch 11.2131 (11.2182), "
  "ind20 -4.5762 (-4.5753), exch-ind 2.4783 (2.4783), disp20 -3.5434 (-3.5429), exch-disp 0.6472 (0.6455), total "
  "-8.5828 (-8.5841); disp20 -> -C6/R^6 at long range")
e("topology", "ALMO-EDA, ETS-NOCV, higher-order SAPT (SAPT2+, open-shell SAPT)", "absent", "E0")
e("topology", "Bond analysis of dimers (all AIMAll properties, Ehrenfest/Feynman forces)", "native", "E2",
  f"{S} --method rhf --bond-analysis", "test_aim_dimer")

# ---------------------------------------------------------------------------------------------------- 2.7 extended
e("extended", "Molecules, ions, radicals, complexes, clusters", "native", "E3", f"{S} --method uhf", "test_scf_native")
e("extended", "Crystals, slabs, chains (1D/2D/3D) with Gaussian orbitals and GTH pseudopotentials: HF and KS "
  "with k-point sampling", "delegated", "E3", "catrina-periodic --preset si-diamond --kmesh 3,3,3", "test_periodic",
  "Sun et al., J. Chem. Phys. 153, 024109 (2020) (PySCF pbc); Ye & Berkelbach, J. Chem. Phys. 154, 131104 (2021)",
  "H2 in a box: PBE = molecule to 1e-5 Eh, HF error falls as L^-3; Si LDA indirect gap 0.50 eV, direct 2.56 eV")
e("extended", "Band structures and densities of states", "delegated", "E2",
  "catrina-periodic --preset si-diamond --bands --dos", "test_periodic", "",
  "path vertices at the special points; DOS integrates to the valence electrons; Si valence width 12 eV")
e("extended", "Wannier functions, electron-phonon coupling in solids, band topology", "absent", "E0")
e("extended", "Periodic MP2 (k points) and DFT+U", "delegated", "E3", "catrina-periodic --preset si-diamond --method rhf --mp2",
  "test_periodic", "Liechtenstein, Anisimov & Zaanen, Phys. Rev. B 52, R5467 (1995); McClain et al., JCTC 13, 1209 (2017)",
  "KRHF/KMP2 on a 1x1x2 mesh = Gamma-point supercell / 2 to 1e-11; DFT+U: U = 0 is KS and dE/dU = E_U/U (Hellmann-"
  "Feynman) to 1e-9")
e("extended", "Periodic CCSD (k points)", "delegated", "E3", "catrina-periodic --preset lih-rocksalt --method rhf --ccsd --basis gth-szv --kmesh 1,1,1",
  "test_periodic", "McClain, Sun, Chan & Berkelbach, J. Chem. Theory Comput. 13, 1209 (2017)",
  "KCCSD on a 1x1x2 mesh = Gamma-point CCSD of the doubled cell / 2 to 1e-10 Eh")
e("extended", "Periodic GW/BSE, periodic EOM-CC", "absent", "E0")

# ---------------------------------------------------------------------------------------------------- 2.8 dynamics
e("dynamics", "Born-Oppenheimer MD (velocity Verlet), Bussi and Berendsen thermostats", "native", "E3",
  f"{S} --method rhf --md 50", "test_dynamics", "Bussi, Donadio & Parrinello, J. Chem. Phys. 126, 014101 (2007)")
e("dynamics", "Fewest-switches surface hopping and Ehrenfest dynamics (two-state models), exact wave packets",
  "native", "E3", "catrina-qdyn tully --model 1 --k 25 --exact", "test_qdynamics",
  "Tully, J. Chem. Phys. 93, 1061 (1990)",
  "Tully model 1 at k = 25: FSSH and Ehrenfest = exact split-operator branching within statistics")
e("dynamics", "Nonadiabatic dynamics on ab initio curves (FCI + finite-difference-overlap couplings, diatomics)",
  "native", "E3", "catrina-qdyn diatomic-fssh Li,H --mass 40 --ekin 0.4", "test_nonadiabatic",
  "Hammes-Schiffer & Tully, J. Chem. Phys. 101, 4657 (1994); Baer, Chem. Phys. Lett. 35, 112 (1975)",
  "LiH X/A: strictly diabatic matrix returns E1, E2, d12; exact split-operator branching 0.195 vs FSSH 0.20 and "
  "Ehrenfest 0.18 at E = 0.4 Eh; counted as the wave packet is (beyond x_split at t_end), FSSH = exact within "
  "statistics at 0.1, 0.2 and 0.4 Eh (0.118/0.130, 0.139/0.157, 0.181/0.195); EDC decoherence is too low here; real LiH "
  "mass: adiabatic (< 1e-3) both ways")
e("dynamics", "Multidimensional surface hopping (any dimension; EDC decoherence); on-the-fly SA-CASSCF couplings",
  "native", "E3", "catrina-qdyn lvc-fssh --trajectories 300",
  "test_nonadiabatic", "Tully, J. Chem. Phys. 93, 1061 (1990); Granucci & Persico, J. Chem. Phys. 126, 134114 (2007)",
  "2D conical intersection (linear vibronic coupling): FSSH upper-state population = exact wave packet, MAE 0.036 "
  "over 1500 au with recurrences; PySCF's analytic SA-CASSCF coupling = finite-difference CI overlaps to 1 %; "
  "ensembles of on-the-fly CASSCF trajectories are costly (about a minute per step for ethylene/6-31G* on 2 cores)")
e("dynamics", "Car-Parrinello MD", "absent", "E0")
e("dynamics", "Path-integral MD (PILE thermostat, normal modes), centroid-virial kinetic energy", "native", "E3",
  "catrina-qdyn pimd --beads 64 --temperature 300", "test_qdynamics",
  "Ceriotti, Parrinello, Markland & Manolopoulos, J. Chem. Phys. 133, 124104 (2010)",
  "harmonic oscillator: classical limit with 1 bead, quantum <x^2> and <T> within 4 % with 64 beads; molecular "
  "potentials not yet connected")
e("dynamics", "Ring-polymer MD rates, MCTDH", "absent", "E0")
e("dynamics", "Reactivity along the reaction path: reaction force, reaction electronic flux, reaction works, "
  "profiles of mu, eta, omega, charges and Fukui functions", "native", "E2",
  "catrina-reactivity ts.json --descriptors koopmans", "test_reactivity",
  "Toro-Labbe, J. Phys. Chem. A 103, 4398 (1999); Echegaray & Toro-Labbe, J. Phys. Chem. A 112, 11801 (2008)",
  "F against an analytic barrier (extrema at -+L atanh(1/sqrt 3)); W1 + W2 = barrier exactly; HCN -> HNC IRC")
e("dynamics", "Real-time TDHF/TDDFT (fixed nuclei): kick spectra, laser pulses, time-dependent charges, "
  "populations and frontier descriptors", "native", "E3",
  "catrina-rt mol.xyz --basis sto-3g --kick 1e-4", "test_rt_tddft",
  "Castro, Marques & Rubio, J. Chem. Phys. 121, 3425 (2004); Yabana & Bertsch, Phys. Rev. B 54, 4484 (1996)",
  "peaks = linear-response TDHF to 2e-3 Eh with second-order convergence in dt; energy, trace, idempotency "
  "conserved; absorbed energy = promoted electrons x excitation energy; closed shell, no range-separated hybrids")
e("dynamics", "Classical MD of rigid TIP3P water (RATTLE, NVE / stochastic velocity rescaling), g_OO(r)", "native",
  "E3", "catrina-multiscale md --n-side 4", "test_multiscale",
  "Jorgensen et al., J. Chem. Phys. 79, 926 (1983); Bussi, Donadio & Parrinello, JCP 126, 014101 (2007)",
  "constraints to 1e-12 A; NVE drift < 1 meV/ps for 64 waters; <T> = 300 K; first g_OO peak 2.71 A (TIP3P 2.77)")
e("dynamics", "General force fields for organic molecules (MMFF94/94s, UFF) and their MD", "delegated", "E3",
  "catrina-multiscale ff CCCC --md-steps 4000", "test_multiscale",
  "Halgren, J. Comput. Chem. 17, 490 (1996), doi:10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P; "
  "implementation of RDKit (open-source cheminformatics, https://www.rdkit.org; validated with release 2026.09.3)",
  "gradients = finite differences (an RDKit position-caching quirk found by the energy test and worked around); "
  "n-butane gauche - anti 0.78 kcal/mol; NVE drift < 0.03 kcal/mol over 4 ps; thermostat at 300 K")
e("dynamics", "Biomolecular force fields (AMBER/CHARMM), PME, enhanced sampling, FEP/TI", "absent", "E0",
  note="OpenMM/GROMACS")
e("dynamics", "Transition-state search (P-RFO, Bofill)", "native", "E3", "catrina-ts guess.xyz --method rhf",
  "test_ts", "Baker, J. Comput. Chem. 7, 385 (1986); Bofill, J. Comput. Chem. 15, 1 (1994)")
e("dynamics", "NEB with climbing image (QST2/QST3)", "native", "E2", "catrina-ts --reactant R.xyz --product P.xyz",
  "test_ts", "Henkelman, Uberuaga & Jonsson, J. Chem. Phys. 113, 9901 (2000)")
e("dynamics", "Intrinsic reaction coordinate", "native", "E2", "catrina-ts guess.xyz --irc 20", "test_ts",
  "Fukui, Acc. Chem. Res. 14, 363 (1981)")
e("dynamics", "Reaction networks: master equation (exact), rate equations, kinetic Monte Carlo, time scales",
  "native", "E3", "catrina-network net.yaml --kmc 200", "test_network",
  "Gillespie, J. Phys. Chem. 81, 2340 (1977)",
  "A<->B and A->B->C equal the analytic solutions to 1e-12; 2A->B to 1e-7; KMC mean within 4 standard errors")
e("dynamics", "Canonical variational TST along the IRC (projected Hessians)", "native", "E3",
  "catrina-vtst ts.json --reactant r_scf.json", "test_vtst",
  "Miller, Handy & Adams, J. Chem. Phys. 72, 99 (1980); Truhlar & Garrett, Annu. Rev. Phys. Chem. 35, 159 (1984)",
  "HCN <-> HNC: projected frequencies at s = 0 = saddle-point frequencies within 2 cm-1; k_GT(0) = catrina-rate "
  "TST; k_CVT <= k_TST")
e("dynamics", "Double-ended growing-string method with climbing node", "native", "E2", "catrina-gsm r.xyz p.xyz",
  "test_gsm", "Peters, Heyden, Bell & Chakraborty, J. Chem. Phys. 120, 7877 (2004)",
  "Mueller-Brown: saddle point (-0.8220, 0.6243), E = -40.665, the intermediate minimum and second saddle on the "
  "path; molecular runs end with P-RFO and a Hessian certificate")
e("dynamics", "Multidimensional nuclear tunnelling along the IRC: zero- and small-curvature (ZCT, SCT)", "native",
  "E2", "catrina-vtst ts.json --reactant r_scf.json --tunnelling zct,sct", "test_vtst",
  "Skodje, Truhlar & Garrett, J. Phys. Chem. 85, 3019 (1981); Page & McIver, J. Chem. Phys. 88, 922 (1988); "
  "Liu, Lu, Gonzalez-Lafont, Truhlar & Garrett, J. Am. Chem. Soc. 115, 2408 (1993)",
  "against the exact 2D quantum rate (catrina.crp) on a curved valley: ZCT 0.86 (no curvature; = 1D semiclassical "
  "error) to 0.61 (c = 0.6, 150 K) of exact, SCT 1.4-4.9 times exact for c = 0.3-0.6 (small-curvature overshoot on "
  "this model); Page-McIver curvature = geometric curvature (1e-4 model, 3 % HCN); SCT mass = Pilgrim's (test)")
e("dynamics", "One-dimensional tunnelling: exact quantum kappa, uniform semiclassical kappa, ring-polymer instanton",
  "native", "E3", "catrina-tunnel eckart --barrier 10 --imag-freq 1500", "test_tunnelling",
  "Bell, The Tunnel Effect in Chemistry (1980); Richardson & Althorpe, J. Chem. Phys. 131, 214106 (2009)",
  "exact P(E) = Poeschl-Teller analytic (1e-6); exact kappa = analytic Eckart (3e-5); semiclassical parabola = "
  "Bell (5e-4); instanton action -> WKB action; instanton kappa within 2-15 % of exact below 0.9 Tc")
e("dynamics", "RPMD below the crossover temperature (1D): mean-force centroid PMF, free-energy-maximum dividing surface, MC-started recrossing", "native",
  "E3", "", "test_rpmd", "Craig & Manolopoulos, J. Chem. Phys. 123, 034102 (2005), doi:10.1063/1.1954769",
  "asymmetric Eckart of Craig & Manolopoulos (natural units, 256 beads) against their published RPMD kappa: beta = "
  "2, 4, 6, 8, 10, 12: 1.18, 1.97, 5.31, 27.5, 318, 6380 against 1.2, 2.0, 5.3, 28, 310, 6400 (the last with a "
  "+-32 % statistical error in the static factor); validation/tunnelling/rpmd_asymmetric_eckart_lowT.json. "
  "Preconditioned Crank-Nicolson moves of the internal modes (no importance weights). One dimension; the "
  "D-dimensional version is the entry RPMD in D dimensions below the crossover")
e("dynamics", "RPMD rate theory (Bennett-Chandler, centroid PMF by exact free-ring-polymer sampling)", "native",
  "E3", "catrina-tunnel eckart --barrier 12.55 --imag-freq 1097 --temperatures 300 --rpmd 32", "test_rpmd",
  "Craig & Manolopoulos, J. Chem. Phys. 122, 084106 (2005), doi:10.1063/1.1850093; Craig & Manolopoulos, "
  "J. Chem. Phys. 123, 034102 (2005), doi:10.1063/1.1954769",
  "parabolic barrier = Bell's kappa within the sampling error (RPMD is exact there); one bead = classical; "
  "symmetric Eckart 4-21 % below the exact quantum kappa (500-200 K), as known for RPMD; D dimensions: see below")
e("dynamics", "Multidimensional ring-polymer instanton (N beads, D dimensions, fluctuation prefactor)", "native",
  "E3", "", "test_rpmd", "Richardson & Althorpe, J. Chem. Phys. 131, 214106 (2009); Richardson, J. Chem. Phys. "
  "148, 200901 (2018)",
  "separable 2D: independent of N within 1.2 %, = 1D instanton (1 %), = exact quantum (2 %); curved valley "
  "(c = 0-0.6, 150-300 K): 1.06-1.16 times the exact 2D quantum rate. Python API on analytic potentials; on-the-fly "
  "molecular instantons are not wired")
e("dynamics", "Exact 2D quantum cumulative reaction probability and thermal rate (coupled channels)", "native", "E3",
  "", "test_crp", "Miller, J. Chem. Phys. 62, 1899 (1975); Colbert & Miller, "
  "J. Chem. Phys. 96, 1982 (1992)",
  "Numerov x sinc-DVR with exact discrete channel boundary conditions; unitarity 1e-14; separable = 1D exact x "
  "channels (2e-5); reference for SCT, instanton and RPMD (validation/tunnelling/curved_2d.json)")
e("dynamics", "RPMD in D dimensions below the crossover (pCN chains, spline mean-force integration, free-energy-maximum plane)", "native",
  "E3", "", "test_rpmd", "Craig & Manolopoulos, J. Chem. Phys. 123, 034102 (2005), doi:10.1063/1.1954769",
  "rpmd.rpmd_rate_nd_lowT; separable 2D valley (c = 0) against the exact separable RPMD (1D low-temperature RPMD "
  "x transverse ring-polymer partition function): 300 K, 64 beads 1.570e-15 vs 1.5525e-15 (+1.1 %); 200 K, 96 "
  "beads 9.87e-20 (61 planes) and 9.54e-20 (31 planes) vs 9.83e-20 +- 7 % (the 1D reference needed 40000 sweeps: "
  "8.31e-20 with 12000); RPMD = 0.57 of the exact quantum rate at 200 K; trapezoid integration of the mean force "
  "gave +7 % at 300 K, hence the spline")
e("dynamics", "RPMD in D dimensions (planar centroid surface, mean-force integration, MCMC, recrossing)", "native",
  "E2", "", "test_crp", "Craig & Manolopoulos 2005; Suleimanov, Collepardo-Guevara & Manolopoulos, Comput. Phys. "
  "Commun. 182, 92 (2011)",
  "static factor, separable, 300 K, 64 beads, against the exact transfer-matrix centroid density (new: "
  "catrina.rpmd.centroid_density_1d_exact): 1.0136, 1.0066, 0.9961 for three seeds; with curvature (c = 0.6) "
  "three seeds scatter by +-20 % against a reported 2 % error, hence E2; below the crossover use "
  "rpmd_rate_nd_lowT (next entry); the exact 1D reference itself is limited by double precision to rho_c/rho_free > 1e-11 "
  "(300 K here, not below the crossover); planes only, no on-the-fly molecular RPMD")
e("dynamics", "Semiclassical transition-state theory (SCTST): VPT2 at the saddle point, Miller's multidimensional anharmonic transmission", "native", "E3",
  "catrina-methods sctst ts.xyz --method rhf --basis sto-3g", "test_sctst",
  "Miller et al., Chem. Phys. Lett. 172, 62 (1990); Nguyen, Stanton & Barker, Chem. Phys. Lett. 499, 9 (2010)",
  "1D Eckart: within 20 % of the exact quantum transmission from 5e-10 to 1; 2D curved valley against the exact "
  "coupled-channel rate: separable 4-11 %, c = 0.3 37 % (200 K) / 7 % (500 K), c = 0.6 factor 3.8 at 200 K (local "
  "expansion, like SCT); molecules: catrina-methods sctst at a saddle from catrina-ts (rigid-body modes projected; "
  "H3/UHF imaginary frequency = catrina-ts to 1 cm-1); no Coriolis terms; rates combine N(E) with the reactant "
  "partition function")
e("dynamics", "Large-curvature tunnelling (straight lines) and muOMT along the IRC", "native", "E2",
  "catrina-vtst ts_ts.json --reactant r_scf.json --tunnelling zct,sct,lct", "test_crp",
  "Garrett, Truhlar, Wagner & Truhlar, J. Chem. Phys. 78, 4400 (1983); Fernandez-Ramos & Truhlar, J. Chem. Theory "
  "Comput. 1, 1063 (2005); Liu et al., J. Am. Chem. Soc. 115, 2408 (1993)",
  "ground-state straight lines between equal-V_a^G points, full potential on the line + local ZPE (energies "
  "computed along the lines: 30 x 16 per run); = ZCT for a straight path; curved 2D valley: LCT 0.08-0.46 and SCT "
  "1.9-3.7 of the exact rate (so muOMT = SCT there); HCN -> HNC RHF/STO-3G, 300 K: ZCT 1129, SCT 2117, LCT 1374, muOMT 2233. No excited-state LCT "
  "channels (LCG4), so E2")
e("dynamics", "Exact cumulative reaction probability with complex absorbing potentials (any 2D geometry)", "native", "E3",
  "", "test_crp_cap", "Seideman & Miller, J. Chem. Phys. 96, 4412 (1992); Manolopoulos, J. Chem. Phys. 117, 9552 (2002)",
  "catrina.crp_cap: N(E) = 4 Tr[eps_r G+ eps_p G] on a grid (8th-order finite differences, one sparse LU per "
  "energy, randomized trace), transmission-free absorbers; = the Numerov coupled-channel CRP of the curved valley to "
  "1e-4 (0.7 % at 0.6 mEh above threshold); reaches L-shaped A + BC geometries that catrina.crp cannot")
e("dynamics", "Molecular RPMD: collinear atom-diatom reactions on an ab initio surface computed by CATRINA, with the exact quantum rate on it",
  "native", "E2", "", "test_crp_cap",
  "Craig & Manolopoulos, J. Chem. Phys. 123, 034102 (2005), doi:10.1063/1.1954769; Delves, Nucl. Phys. 20, 275 (1960)",
  "catrina.rpmd_collinear: H + H2 on FCI/cc-pVTZ (675 points, spline within 0.002 kcal/mol of off-grid FCI; barrier "
  "9.938 kcal/mol, 1489i cm-1); mass-scaled Jacobi coordinates; exact n-bead reactant ring polymer; RPMD against "
  "the exact CAP rate on the same surface, RPMD/exact = 0.74, 0.70, 0.62, 0.48 at 1000, 500, 300, 200 K (static-factor errors 7, 14, 4, 4 %; recrossing 0.60-0.75; validation/tunnelling/rpmd_collinear_h3.json). Found and fixed: the "
  "reactant reference used the plane-projected Hessian (2x too large K with an oblique valley). Not on-the-fly "
  "(direct dynamics would need ~1e8 electronic-structure calls); full-dimensional polyatomic RPMD absent")
e("dynamics", "Molecular RPMD for more than three atoms in reduced coordinates (A + B-CH3 along the C3 axis: all a1 "
  "motions, 4D reaction-surface Hamiltonian), with exact CAP rates on the relaxed and vibrationally adiabatic 2D surfaces",
  "native", "E2", "", "test_rpmd_reduced",
  "Carrington & Miller, J. Chem. Phys. 81, 3942 (1984), doi:10.1063/1.448160; Bowman, Adv. Chem. Phys. 61, 115 "
  "(1985); Suleimanov, Allen & Green, Comput. Phys. Commun. 184, 833 (2013), doi:10.1016/j.cpc.2012.10.017",
  "catrina.rpmd_reduced: H + CH4 -> H2 + CH3 on UCCSD(T)//UMP2/6-31G** grids (1080 + 324 points; barrier 18.18 "
  "kcal/mol, 1856i cm-1 relaxed 2D, 1554i cm-1 4D). Kinetic energy exactly diagonal (metric checked to 1e-6). "
  "Relaxed 2D: RPMD/exact CAP = 0.87, 0.80, 1.29 at 1000, 500, 300 K. 4D RPMD: separable limit = 2D RPMD x "
  "spectator ring-polymer q (0.91 +- 0.07); one bead = 3D quadrature on the same planes (0.97-0.99 at 1000 K); two "
  "reference planes agree to 12 %; 4D RPMD / adiabatic-sum CAP = 0.57, 0.57, 0.32 (1000, 500, 300 K), the first two consistent with harmonic "
  "TST (0.72) times RPMD/exact of the 2D surface: the adiabatic reference misses the mixing of the umbrella into "
  "the reaction mode. Harmonic spectators about the relaxed path; validation/tunnelling/rpmd_reduced_h_ch4.json. "
  "e modes (seventeenth round): curvilinear UMP2 e frequencies on the coarse grid (Cartesian displacements gave "
  "spurious imaginary bends), zero point added adiabatically (barrier 18.18 -> 19.00 kcal/mol); relaxed+e RPMD/exact "
  "= 0.83, 0.82, 0.94 at 1000, 500, 300 K; full-dimensional harmonic TST times the 4D+e RPMD factor, with the "
  "UCCSD(T)/CBS(D,T) barrier (14.85 kcal/mol) computed by CATRINA, = experiment (Sutherland, Su & Michael 2001) "
  "x 0.77, 0.87, 1.26 at 1000, 500, 300 K; validation/tunnelling/rpmd_reduced_h_ch4_emodes.json. Explicit e "
  "(eighteenth round): the three CH3 e pairs as a harmonic bath in 10D RPMD (bend adiabatic: as an explicit "
  "40 cm-1 coordinate at the reactant it could not be sampled, K 13x too large); RPMD/harmonic-TST factor 1.15, "
  "2.27, 19.3 against 0.96, 2.41, 18.4 with adiabatic e; rate = experiment x 0.92, 0.82, 1.32 "
  "(validation/tunnelling/rpmd_reduced_h_ch4_explicit_e.json). Twentieth round: the H-H-C bend as a 2D hindered rotor "
  "in the scanned UMP2 bending potential (324 points x 12 angles, G_eff from the e-mode frequency): saddle 554 "
  "cm-1 (harmonic 555), free rotation at large r1; kappa 1.09, 2.03, 16.7, rate = experiment x 0.88, 0.73, 1.14 "
  "(validation/tunnelling/rpmd_reduced_h_ch4_bend_rotor.json)")
e("dynamics", "On-the-fly full-dimensional molecular RPMD (interpolated bimolecular dividing surfaces), quantum instanton",
  "absent", "E0", note="collinear A + BC (catrina.rpmd_collinear) and A + B-CH3 in the 4D a1 subspace "
  "(catrina.rpmd_reduced) on grid ab initio surfaces exist")
e("dynamics", "Electron-transfer rates: Marcus, Marcus-Levich-Jortner, exact golden rule of displaced oscillators, "
  "Landau-Zener transmission and adiabaticity, McConnell superexchange", "native", "E3",
  "catrina-et rate --model mlj --coupling 10 --dG -0.4 --reorganization 0.2 --mode 1500,1.0",
  "test_electron_transfer", "Marcus, J. Chem. Phys. 24, 966 (1956); Jortner, J. Chem. Phys. 64, 4860 (1976); "
  "Newton & Sutin, Annu. Rev. Phys. Chem. 35, 437 (1984); McConnell, J. Chem. Phys. 35, 508 (1961)",
  "Marcus = classical limit of the exact golden rule (1e-12 with a classical bath); MLJ = exact golden rule "
  "within the thermal population of the quantum mode; Landau-Zener = time-dependent Schroedinger equation "
  "(1e-5); McConnell -> exact chain diagonalization; four-point reorganization from given energies only")
e("dynamics", "Electronic couplings: two-state splitting and generalized Mulliken-Hush from SA-CASSCF/NEVPT2",
  "native", "E3", "catrina-et coupling dimer.xyz --charge 1 --basis aug-cc-pvdz", "test_electron_transfer",
  "Cave & Newton, Chem. Phys. Lett. 249, 15 (1996); Kubas et al., J. Chem. Phys. 140, 104105 (2014) (HAB11)",
  "ethylene dimer cation (HAB11, MRCI+Q): 513.9/273.2/143.8/73.8 meV at 3.5/4.0/4.5/5.0 A against "
  "519.2/270.8/137.6/68.5; GMH = exact for two-state models")
e("dynamics", "CDFT/FODFT couplings, PCET rates, spin-vibronic and SOC-mediated electron transfer", "absent", "E0",
  note="couplings come from multireference states (catrina-et coupling); no constrained DFT")
e("dynamics", "Relativistic scattering and tunnelling: one-dimensional Dirac equation, stationary (transfer matrix) and "
  "time-dependent (split operator), transmission, reflection, Klein regime", "native", "E3",
  "catrina-tunnel dirac --V0 2 --width 1 --kinetic 0.5,1.5,3", "test_dirac_scattering",
  "Klein, Z. Phys. 53, 157 (1929); Calogeracos & Dombey, Contemp. Phys. 40, 313 (1999)",
  "c -> infinity = Schroedinger rectangular barrier (2e-5); Klein step = analytic; T + R = 1; resonances T = 1; "
  "packet propagation = stationary result (smooth barrier, 1e-5). One dimension, model potentials: no molecular "
  "or three-dimensional Dirac scattering")
e("dynamics", "Transition-state theory rate constants; Wigner and Eckart tunnelling", "native", "E3",
  "catrina-rate --reactant R.json --ts TS.json --product P.json", "test_kinetics_thermo",
  "Eyring, J. Chem. Phys. 3, 107 (1935); Wigner, Z. Phys. Chem. B 19, 203 (1932); Eckart, Phys. Rev. 35, 1303 (1930)",
  "Eckart transmission = Schroedinger equation integrated numerically (1e-8); hbar^2 limit checked")
e("dynamics", "Bond scans (dissociation curves)", "native", "E2", f"{S} --method rhf --scan 1,2,0.9,3.0,12",
  "test_benchmark", "", "also catrina-benchmark --dimer for Hamiltonian x method matrices")
e("dynamics", "Genetic algorithm for clusters", "native", "E3", "catrina-ga LJ13", "test_ga_dock",
  "Deaven & Ho, Phys. Rev. Lett. 75, 288 (1995); Wales & Doye, J. Phys. Chem. A 101, 5111 (1997)")
e("dynamics", "Docking (Lamarckian GA, quantum rescoring)", "native", "E2", "catrina-dock host.xyz lig.xyz",
  "test_ga_dock", "Morris et al., J. Comput. Chem. 19, 1639 (1998)")

# ---------------------------------------------------------------------------------------------------- 2.9 environment
e("environment", "C-PCM, COSMO, IEF-PCM, SS(V)PE", "native", "E3", f"{S} --method rhf --pcm IEF-PCM --solvent water",
  "test_solvation", "Tomasi, Mennucci & Cammi, Chem. Rev. 105, 2999 (2005)")
e("environment", "SMD solvation free energies", "delegated", "E4", "catrina-methods smd mol.xyz --method rks --xc m05-2x --basis 6-31g*",
  "test_methods_extra", "Marenich, Cramer & Truhlar, J. Phys. Chem. B 113, 6378 (2009)",
  "15 neutral solutes in water at M05-2X/6-31G* (tools/smd_validation.py): MSE -0.16, MUE 0.47 kcal/mol against "
  "the Minnesota Solvation Database; water itself is the one outlier (-8.9 vs -6.3 kcal/mol), and Q-Chem's independent SMD gives -8.75 (M06-2X/6-31G*): a property of SMD, not of the implementation",
  bench={"tool": "tools/smd_validation.py", "systems": 15, "statistic": "MSE -0.16, MUE 0.47 kcal/mol",
         "reference": "Minnesota Solvation Database"})
e("environment", "COSMO-RS family: COSMO-SAC 2002 and COSMO-SAC-dsp activity coefficients", "native", "E4",
  "catrina-methods cosmosac solute.xyz --solvent water.xyz --basis def2-tzvp", "test_cosmosac",
  "Hsieh, Lin & Vrabec, Fluid Phase Equilib. 367, 109 (2014); Bell et al., J. Chem. Theory Comput. 16, 2635 (2020)",
  "dsp model = NIST reference values to 4e-5 in ln gamma (300 mixtures, tools/cosmosac_bell_check.py); ln gamma_inf "
  "on CATRINA's own surfaces MAE 0.66 over 9 pairs, as with the DMol3 profiles the parameters were fitted to (0.64); "
  "water in n-hexane ~6 too high with either surface (a model limit); 2002 model MAE 1.6",
  bench={"tool": "tools/cosmosac_validation.py", "systems": 10,
         "statistic": "ln gamma_inf MAE 1.19 (dsp, 10 pairs), 0.66 without water in n-hexane",
         "reference": "experimental infinite-dilution activity coefficients (DECHEMA; IUPAC-NIST SDS 81)"})
e("environment", "Electrostatic embedding (point charges, QM/MM without the MM part)", "native", "E2",
  f"{S} --method rhf --point-charges q.txt", "test_properties")
e("environment", "ONIOM2 with hydrogen link atoms (any two PySCF levels)", "native", "E3",
  "catrina-multiscale oniom solute.xyz --model 2,6 --cuts 2-1", "test_multiscale",
  "Svensson et al., J. Phys. Chem. 100, 19357 (1996); Chung et al., Chem. Rev. 115, 5678 (2015)",
  "equal levels = the real system to 1e-10; g-factor link geometry; ONIOM(MP2:HF) between HF and MP2")
e("environment", "QM/MM electrostatic embedding in TIP3P water", "native", "E3", "catrina-multiscale qmmm dimer.xyz --nqm 3",
  "test_multiscale", "Senn & Thiel, Angew. Chem. Int. Ed. 48, 1198 (2009)",
  "TIP3P energy = ASE to 1e-8; analytic QM gradients in the charges + LJ = finite differences to 1e-6")
e("environment", "QM/MM with general force fields, polarizable MM, QM/MM MD", "absent", "E0")
e("environment", "Frozen-density embedding", "native", "E2", f"{S} --method rks --fde env.xyz", "test_embedding",
  "Wesolowski & Warshel, J. Phys. Chem. 97, 8050 (1993)")
e("environment", "Density matrix embedding theory (one-shot, FCI impurity solver, chemical-potential fit)",
  "native", "E2", "catrina-methods dmet h6.xyz --basis sto-3g --dmet-fragments size:1", "test_advanced_correlation",
  "Knizia & Chan, Phys. Rev. Lett. 109, 186404 (2012); Wouters et al., J. Chem. Theory Comput. 12, 2706 (2016)",
  "exact limits: one fragment = FCI (1e-9), impurities spanning the molecule = FCI (1e-7); one-site H6 within "
  "1 mEh of FCI. No correlation-potential self-consistency, closed shells, FCI solver only")
e("environment", "Polarizable embedding, Green's-function embedding", "absent", "E0",
  note="self-consistent DMET: see correlation")
e("environment", "Uniform electric field (all Hamiltonians, before decoupling)", "native", "E2",
  f"{S} --method rhf --field 0,0,0.001", "test_properties")

# ---------------------------------------------------------------------------------------------------- 2.10 properties
e("properties", "Dipole moment (finite field, all Hamiltonians)", "native", "E3", f"{S} --method dhf --field 0,0,0.001",
  "test_properties")
e("properties", "Static polarizability (analytic and finite field)", "native", "E3", f"{S} --method rhf --polarizability",
  "test_properties")
e("properties", "Static first hyperpolarizability beta", "delegated", "E2", "catrina-methods hyperpol mol.xyz",
  "test_methods_extra", "", "analytic CPHF (PySCF) = CATRINA's finite-field second derivatives of the dipole (1e-2 au)")
e("properties", "Molecular electron-phonon couplings", "delegated", "E2", "catrina-methods eph mol.xyz --check", "test_methods_extra",
  "", "analytic = finite differences; needs an optimized geometry (rotations otherwise mix in)")
e("properties", "Electric field gradients (NR, X2C, 4c)", "native", "E2", f"{S} --method dhf --efg", "test_properties")
e("properties", "Magnetizability (GIAO)", "delegated", "E3", f"{S} --method rhf --magnetizability",
  "test_magnetizability", "", "PySCF-properties; common-origin result = finite magnetic field (complex RHF) to "
  "1e-5 au; the GIAO tensor is independent of the molecule's position")
e("properties", "Orbital-relaxed correlated properties (MP2, CCSD)", "native", "E3", "", "test_correlated_properties")
e("properties", "Geometry optimization (any level)", "native", "E2", f"{S} --method rhf --optimize", "test_inputfile")
e("properties", "Thermochemistry (ZPE, H, S, G; RRHO)", "native", "E3", f"{S} --method rhf --frequencies",
  "test_kinetics_thermo", "McQuarrie, Statistical Mechanics (Harper & Row, 1976); Chase, NIST-JANAF Thermochemical Tables, 4th ed., "
  "J. Phys. Chem. Ref. Data Monograph 9 (1998), online as NIST SRD 13, doi:10.18434/T42S31 (water, H2O(g))",
  "S(298.15 K) of H2O within 0.2 J/(mol K) of JANAF with experimental frequencies")
e("properties", "Equilibrium constants K_p, K_c from thermochemistry", "native", "E2",
  "catrina-network --equilibrium --reactants a.json --products b.json", "test_network", "",
  "K = kf/kb of TST through one transition state exactly; K_c = K_p (cRT/p)^-dn")
e("properties", "Solubility", "absent", "E0")
e("properties", "Natural orbitals and occupations", "native", "E2", f"{S} --method rhf --natural-orbitals ccsd",
  "test_inputfile")

# ---------------------------------------------------------------------------------------------------- 2.11 ML / QC
e("ml", "Gaussian-process potential-energy surfaces (Matern-5/2 ARD, analytic forces)", "native", "E3",
  "catrina-ml mol.xyz --method rhf --basis sto-3g", "test_ml_potential",
  "Rasmussen & Williams, Gaussian Processes for Machine Learning (2006)",
  "water HF/STO-3G: held-out MAE 0.15-0.4 mEh with 30-40 points; forces = finite differences of the mean; "
  "one molecule's surface (descriptor not permutation-invariant)")
e("ml", "Neural-network potentials, neural wave functions, ML functionals", "absent", "E0")
e("ml", "Active learning and uncertainty quantification of GP surfaces", "native", "E3", "catrina-ml ...",
  "test_ml_potential", "Uteva, Graham, Wilkinson & Wheatley, J. Chem. Phys. 149, 174114 (2018)",
  "largest-sigma sampling beats random sampling at equal cost (MAE and max error); 85-97 % of held-out errors "
  "within 2 sigma")
e("ml", "Bayesian optimization of geometries or parameters", "absent", "E0")
e("ml", "Quantum computing: Jordan-Wigner qubit Hamiltonian, Pauli strings, VQE-UCCSD, phase estimation "
  "(exact state-vector simulation)", "native", "E3", "catrina-quantum h2.xyz --vqe --qpe 10", "test_quantum",
  "Peruzzo et al., Nat. Commun. 5, 4213 (2014); Kitaev, arXiv:quant-ph/9511026 (1995)",
  "H2: 15 Pauli strings, the qubit spectrum contains PySCF's FCI, VQE = FCI to 1e-8; LiH CAS(2,4) = CASCI; no "
  "hardware noise model")
e("data", "Wave-function files: Molden, WFX/WFN, cube, CATRINA checkpoints", "native", "E3",
  f"{S} --method rhf --wfx", "test_wfn_fields,test_wavefunction_io,test_inputfile")
e("data", "Readers of ORCA .gbw and other programs' files", "native", "E3", "catrina-convert mol.gbw",
  "test_orca_gbw,test_wavefunction_io")
e("data", "QCSchema output (AtomicResult of catrina-scf results)", "native", "E3",
  "catrina-convert mol_rhf_scf.json --qcschema mol_qcschema.json", "test_interop",
  "Smith et al., WIREs Comput. Mol. Sci. 11, e1491 (2021)",
  "validated by MolSSI's qcelemental models (optional dependency); energies and nuclear repulsion carried "
  "exactly; QCSchema input (running CATRINA from an AtomicInput) is not implemented")
e("data", "TREXIO export of any wave function CATRINA reads", "delegated", "E3",
  "catrina-convert mol_scf.molden --trexio mol.h5", "test_interop",
  "Posenitskiy et al., J. Chem. Phys. 158, 174801 (2023)",
  "written by pyscf.tools.trexio; checked by rebuilding the SCF energy from the file with the TREXIO library "
  "alone (RHF and UHF, 1e-7 Eh) and the orthonormality of the stored orbitals; TREXIO import, CI vectors and "
  "relativistic spinors are not exported")
e("data", "Per-result certificate (what was checked and what was not)", "partial", "E2",
  f"{S} --method rhf --basis sto-3g", "test_audit_fixes,test_log_beauty", "",
  "the Amoxtli summary at the end of every catrina-scf .log and its HTML report: SCF energy change and gradient "
  "against the thresholds, spin contamination, imaginary frequencies, correlation diagnostics (checked); basis-set "
  "convergence, SCF stability, relativistic effects (listed as not checked, with the tool that checks them); "
  "not yet in catrina-engine and catrina-job logs")
e("data", "Memory guard and admission: orderly stop instead of a crash, suggested memory, forced runs", "native", "E2",
  "catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation fci", "test_memguard", "",
  "watchdog on the resident memory of the process tree and a floor on the machine's free memory, exit 75 with "
  "<program>_memory_abort.json; stages that do not fit stop with the estimate and the suggested --memory, "
  "--force-memory / ForceMemory / the interface box run them anyway; smoke run on 2 cores / 8 GB: 163 routes, "
  "none killed, peak 4.3 GB; RLIMIT_DATA only on request (it counts reserved memory and broke PySCF C routines)")
e("data", "Reproducible validation of the atlas on an installation (catrina-validate: report per entry)", "native",
  "E2", "catrina-validate --family environment", "test_validation_suite, test_compendium", "",
  "the installers ship tests/ and its data; per entry: command parses, tests ran, internal identity (E2) and "
  "independent reference (E3) passed on this computer, skips with their reason, libraries against the tested set")
e("data", "Input cards in three spellings: ORCA-style keywords, CATRINA keywords (%options), YAML/JSON", "native",
  "E2", "catrina-job h2.cin --convert yaml", "test_card_syntaxes,test_input_editor_gui", "",
  "the three spellings give the same commands; --convert writes one from another; the card editor of the "
  "interface completes keywords, blocks and options and marks the faulty line")
e("data", "Exact one-electron Dirac and QED references", "native", "E3", "", "test_qed,test_epr,test_hyperfine")
e("data", "Platform check: atlas, self-test, validation, environment and a scheduler round trip in one archive",
  "native", "E2", "catrina-platform-check --quick --no-self-test", "test_platform_check", "",
  "tested on Linux with a local scheduler; Windows (.bat in the installation folder), Miztli (LSF) and Nibi "
  "(Slurm) not yet run: the archive is how those results come back")
e("data", "Distributed-memory (MPI) SCF of one molecule over several nodes (RHF/UHF/RKS/UKS)", "delegated", "E3",
  "catrina-mpi run mol.xyz --method rks --xc pbe0 --basis def2-svp", "test_mpi_scf",
  "mpi4pyscf (github.com/pyscf/mpi4pyscf)",
  "run under mpirun -np N; mpi4pyscf (GPL-3.0, fetched by the user with catrina-mpi fetch, never shipped); 2 processes = serial energy "
  "to 1e-9 Eh (RKS/PBE0, UHF). Its distributed CCSD hangs with PySCF 2.15 and is not offered")
e("data", "IQA/QTAIM of one molecule distributed over MPI ranks (mpirun catrina-scf --iqa)", "native", "E3",
  f"{S} --method rhf --basis cc-pvdz --iqa qtaim", "test_mpi_iqa", "",
  "run as mpirun -np N catrina-scf ...; mpi4py (BSD-2, optional extra catrina[mpi]); gradient paths of the grid points traced in slices, Poisson solves "
  "split by basin (Coulomb) and by orbital-pair block (exchange and 2-RDM), checks split by pair, Allreduce: "
  "2 ranks give the serial tables (water RHF/QTAIM and MP2 2-RDM/Becke, every IQA matrix to 1e-10); the pair "
  "blocks also bound the memory (ethylene/cc-pVDZ MP2 IQA was killed on 8 GB before); the SCF is repeated on every rank; "
  "the engine's ray-based QTAIM (catrina-engine) is not distributed over MPI (it uses the cores of one node)")
e("data", "MPI-distributed correlated methods and GPU kernels beyond J/K and QTAIM density products", "absent",
  "E0", note="correlated methods run on one node (OpenMP); no GPU hardware was available to test further kernels")
e("data", "Benchmark sets from ACCDB (GMTKN55, W4-11/W4-17, MGCDB84, Minnesota): fetch, run, statistics", "native",
  "E4", "catrina-benchsets run GMTKN55 W4-11 --xc pbe0 --dispersion d3bj --basis def2-tzvp", "test_benchsets",
  "Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017); Morgante & Peverati, J. Comput. Chem. 40, 839 (2019)",
  "W4-11 (140 atomization energies), PBE0-D3(BJ)/def2-TZVP: MD -1.61, MAD 3.77, RMSD 5.47 kcal/mol, against "
  "published PBE0 MADs of 3.5-3.7 kcal/mol (large bases); ACCDB (GPL-3.0) is fetched by the user, not shipped; "
  "its unnumbered W4-11 geometries are in bohr (recognized). Other subsets: run, not yet benchmarked here",
  bench={"tool": "validation/benchsets/W4-11_pbe0-d3bj_def2-tzvp.json", "systems": 140,
         "statistic": "MAD 3.77 kcal/mol (PBE0-D3(BJ)/def2-TZVP)", "reference": "W4-11 (Karton et al. 2011)"})
e("data", "NIST CCCBDB comparisons, WTMAD-2 over all of GMTKN55", "absent", "E0",
  note="the tool runs any subset; a full GMTKN55 campaign has not been run")


# ---------------------------------------------------------------------------------------------------- checks
def _parser_for(prog):
    from catrina import programs
    if prog == "catrina-scf":
        from catrina import scf_cli
        return scf_cli.build_parser()
    if prog == "catrina-ts":
        from catrina import scf_cli, ts
        return ts.build_parser(), scf_cli.build_parser()
    if prog in ("catrina-ga",):
        from catrina import ga
        return ga.build_parser()
    if prog in ("catrina-dock",):
        from catrina import dock
        return dock.build_parser()
    if prog in ("catrina-cbs", "catrina-cp", "catrina-rate"):
        return prog in programs.ENTRY
    return prog in programs.ENTRY


def verify(entries=None, run_tests=False, log=print):
    """Checks of every entry against the code. Returns (problems, test results)."""
    entries = entries if entries is not None else A
    problems = []
    from catrina.validation_suite import source_root
    root = source_root()
    if root is None:
        return ([f"the test suite was not found (source checkout, <prefix>/source, $CATRINA_SOURCE): the "
                 f"evidence of {sum(1 for x in entries if x['tests'])} entries cannot be checked here"], {})
    tests_dir = root / "tests"
    for x in entries:
        tag = f"[{x['family']}] {x['item']}"
        if x["status"] not in STATUSES or x["evidence"] not in EVIDENCE:
            problems.append(f"{tag}: unknown status/evidence")
        if x["status"] == "absent" and (x["route"] or x["evidence"] != "E0"):
            problems.append(f"{tag}: absent but with a route or evidence")
        if x["evidence"] == "E4":
            b = x.get("benchmark") or {}
            if not b.get("tool") or not (root / b["tool"]).exists() or int(b.get("systems", 0)) < 10:
                problems.append(f"{tag}: E4 needs a shipped benchmark tool over >= 10 systems")
        if x["status"] in ("native", "delegated") and x["evidence"] in ("E2", "E3", "E4") and not x["tests"]:
            problems.append(f"{tag}: evidence {x['evidence']} without a test")
        for t in x["tests"]:
            if not ((tests_dir / "unit" / f"{t}.py").exists() or (tests_dir / f"{t}.py").exists()):
                problems.append(f"{tag}: test file {t}.py does not exist")
        if x["route"]:
            argv = shlex.split(x["route"])
            p = _parser_for(argv[0])
            if p is False:
                problems.append(f"{tag}: program {argv[0]} does not exist")
            elif p is not True:
                try:
                    import contextlib
                    import io
                    with contextlib.redirect_stderr(io.StringIO()):
                        if isinstance(p, tuple):
                            ta, rest = p[0].parse_known_args(argv[1:])
                            ns = p[1].parse_args(rest or ["x.xyz"])
                        else:
                            ns = p.parse_args(argv[1:])
                except SystemExit:
                    problems.append(f"{tag}: route does not parse: {x['route']}")
                    continue
                if argv[0] == "catrina-scf" and x["status"] != "absent":
                    from catrina import capabilities              # the gate the program applies after parsing
                    msg = capabilities.check(ns)
                    if msg:
                        problems.append(f"{tag}: route is refused by the capability gate: {msg}")
    results = {}
    if run_tests:
        import subprocess
        files = sorted({t for x in entries for t in x["tests"]})
        for t in files:
            f = tests_dir / "unit" / f"{t}.py"
            f = f if f.exists() else tests_dir / f"{t}.py"
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(f)],
                               capture_output=True, text=True, cwd=str(root))
            last = (r.stdout.strip().splitlines() or ["?"])[-1]
            results[t] = {"passed": r.returncode == 0, "summary": last}
            log(f"  {'PASS' if r.returncode == 0 else 'FAIL'}  {t:32s} {last}")
            if r.returncode != 0:
                problems.append(f"test {t} failed: {last}")
    return problems, results


def summary(entries=None):
    entries = entries if entries is not None else A
    out = {}
    for fam, _t in FAMILIES:
        xs = [x for x in entries if x["family"] == fam]
        out[fam] = {s: sum(1 for x in xs if x["status"] == s) for s in STATUSES}
        out[fam]["E3"] = sum(1 for x in xs if x["evidence"] in ("E3", "E4"))      # at least E3
        out[fam]["E4"] = sum(1 for x in xs if x["evidence"] == "E4")
        out[fam]["total"] = len(xs)
    return out


def table_lines(entries=None, only=None):
    entries = entries if entries is not None else A
    L = []
    for fam, title in FAMILIES:
        xs = [x for x in entries if x["family"] == fam and (only is None or x["status"] in only)]
        if not xs:
            continue
        L.append("")
        L.append(f"{title}")
        for x in xs:
            L.append(f"  {x['status']:9s} {x['evidence']}  {x['item']}" + (f"   [{x['note']}]" if x["note"] else ""))
    return L


def latex(entries=None):
    """The atlas as LaTeX longtables (one per family), for the manual."""
    entries = entries if entries is not None else A

    def esc(s):
        rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
               "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        return "".join(rep.get(c, c) for c in s)
    col = {"native": "okgreen", "delegated": "papel3", "external": "papel6", "partial": "marigold", "absent": "black!35"}
    L = ["% generated by catrina-atlas --latex (catrina/atlas.py): do not edit"]
    sm = summary(entries)
    L.append(r"\begin{center}\small\begin{tabular}{@{}l" + "r" * 8 + r"@{}}\toprule")
    L.append(r"\bfseries family & \bfseries native & \bfseries delegated & \bfseries external & \bfseries partial & "
             r"\bfseries absent & \bfseries $\ge$E3 & \bfseries E4 & \bfseries total\\\midrule")
    for fam, title in FAMILIES:
        s = sm[fam]
        L.append(f"{esc(title.split(':')[0])} & {s['native']} & {s['delegated']} & {s['external']} & {s['partial']} & "
                 f"{s['absent']} & {s['E3']} & {s['E4']} & {s['total']}\\\\")
    tot = {k: sum(sm[f][k] for f, _ in FAMILIES) for k in list(STATUSES) + ["E3", "E4", "total"]}
    L.append(r"\midrule\bfseries all & " + " & ".join(str(tot[k]) for k in list(STATUSES) + ["E3", "E4", "total"])
             + r"\\")
    L.append(r"\bottomrule\end{tabular}\end{center}")
    for fam, title in FAMILIES:
        xs = [x for x in entries if x["family"] == fam]
        L.append(rf"\subsection*{{{esc(title)}}}")
        L.append(r"\begin{longtable}{@{}>{\raggedright}p{5.6cm}>{\centering}p{1.55cm}>{\centering}p{0.6cm}"
                 r">{\raggedright\arraybackslash}p{7.4cm}@{}}")
        L.append(r"\toprule\bfseries item & \bfseries status & \bfseries ev. & \bfseries how / evidence / reference\\"
                 r"\midrule\endhead")
        for x in xs:
            how = []
            if x["route"]:
                how.append(r"\texttt{\footnotesize " + esc(x["route"]) + "}")
            if x["tests"]:
                how.append(r"\emph{tests:} " + esc(", ".join(x["tests"])))
            if x["refs"]:
                how.append(esc("; ".join(x["refs"])))
            if x["note"]:
                how.append(r"\textit{" + esc(x["note"]) + "}")
            L.append(rf"{esc(x['item'])} & \textcolor{{{col[x['status']]}}}{{\bfseries {x['status']}}} & "
                     rf"{x['evidence']} & {{\footnotesize " + r"\newline ".join(how) + r"}\\")
        L.append(r"\bottomrule\end{longtable}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-atlas", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--absent", action="store_true", help="only what CATRINA does not compute")
    ap.add_argument("--status", default="", help="comma list of statuses to show")
    ap.add_argument("--family", default="", help="one family (scf, correlation, relativity, ...)")
    ap.add_argument("--verify", action="store_true", help="check routes and test files against the code")
    ap.add_argument("--run-tests", action="store_true", help="with --verify: run the tests that are the evidence")
    ap.add_argument("--json", default="", metavar="FILE")
    ap.add_argument("--latex", default="", metavar="FILE")
    ap.add_argument("--dossier", default="", metavar="FILE.md", help="audit dossier of every entry (and FILE.json)")
    ap.add_argument("--report", default="", metavar="DIR", help="with --dossier: a catrina-validate report folder "
                    "(report.json, smoke.json) whose measured state goes into the dossier")
    a = ap.parse_args(argv)
    xs = [x for x in A if not a.family or x["family"] == a.family]
    if a.dossier:
        import json as _json
        val = smk = None
        if a.report:
            rp = Path(a.report)
            val = _json.loads((rp / "report.json").read_text()) if (rp / "report.json").exists() else None
            smk = _json.loads((rp / "smoke.json").read_text()) if (rp / "smoke.json").exists() else None
        d = dossier(xs, val, smk)
        Path(a.dossier).write_text(dossier_markdown(d, (val or smk or {}).get("environment")))
        Path(a.dossier).with_suffix(".json").write_text(_json.dumps(d, indent=1))
        print(f"dossier of {len(d)} entries: {a.dossier}")
        return 0
    only = ("absent",) if a.absent else tuple(s for s in a.status.split(",") if s) or None
    sm = summary(xs)
    print("CATRINA Scientific Capability Atlas")
    print(f"{'family':14s} {'native':>7s} {'deleg.':>7s} {'extern.':>7s} {'partial':>7s} {'absent':>7s} {'E3':>5s}")
    for fam, _t in FAMILIES:
        s = sm[fam]
        if s["total"]:
            print(f"{fam:14s} {s['native']:7d} {s['delegated']:7d} {s['external']:7d} {s['partial']:7d} "
                  f"{s['absent']:7d} {s['E3']:5d}")
    print("\n".join(table_lines(xs, only)))
    rc = 0
    if a.verify:
        print("\nverification against the code:")
        problems, results = verify(xs, run_tests=a.run_tests)
        for p in problems:
            print("  PROBLEM", p)
        print(f"  {len(xs)} entries, {len(problems)} problems")
        rc = 1 if problems else 0
    if a.json:
        Path(a.json).write_text(json.dumps({"entries": xs, "summary": sm, "evidence": EVIDENCE}, indent=1))
    if a.latex:
        Path(a.latex).write_text(latex(xs), encoding="utf-8")
    return rc




# ------------------------------------------------------------------------------------------ audit dossier
THIRD_PARTY = ("pyscf.prop", "pyscf.dispersion", "pyscf.pbc", "pyblock2", "block2", "ase", "rdkit", "cclib", "jax",
               "numba", "cupy", "gpu4pyscf", "mpi4py", "yaml", "vtk", "zquatev", "basis_set_exchange", "pyscf")


def _modules_of(root, entry):
    """CATRINA modules behind an entry: the program of its route and the modules its tests import."""
    import re
    from catrina import programs
    mods = []
    if entry["route"]:
        argv = shlex.split(entry["route"])
        if argv[0] in programs.ENTRY:
            mods.append(programs.ENTRY[argv[0]][0])
        opt_mod = {"--correlation": "catrina.correlation", "--iqa": "catrina.iqa", "--current-density":
                   "catrina.currents", "--aim-all": "catrina.aim_dimer", "--charges": "catrina.charges",
                   "--excited": "catrina.excited", "--frequencies": "catrina.geometry"}
        mods += [m for o, m in opt_mod.items() if o in argv]
    for t in entry["tests"]:
        f = root / "tests" / "unit" / f"{t}.py"
        f = f if f.exists() else root / "tests" / f"{t}.py"
        if f.exists():
            src = f.read_text(errors="replace")
            for m in re.findall(r"from catrina(?:\.([\w.]+))? import ([\w, ]+)", src):
                if m[0]:
                    mods.append("catrina." + m[0])
                else:
                    mods += ["catrina." + n.strip().split(" as ")[0] for n in m[1].split(",") if n.strip()]
            mods += ["catrina." + m for m in re.findall(r"catrina\.([a-z_][\w]*)", src)]
    out = []
    for m in mods:
        if m not in out and (root / "src" / (m.replace(".", "/") + ".py")).exists():
            out.append(m)
    return out


OPTION_DEPS = {"--magnetizability": "pyscf.prop", "--ssc": "pyscf.prop", "--nmr": "pyscf.prop",
               "--hyperfine": "pyscf.prop", "--nics": "pyscf.prop", "--dispersion": "pyscf.dispersion",
               "dmrg": "block2", "--gpu": "cupy", "--wfx": "", "--pcm": "pyscf.solvent"}
CLI_MODULES = ("catrina.scf_cli", "catrina.methods_extra", "catrina.programs")


def _task_source(root, task):
    """The source of the catrina-methods task function registered as @task(task, ...)."""
    import re
    src = (root / "src" / "catrina" / "methods_extra.py").read_text(errors="replace")
    m = re.search(rf'@task\("{re.escape(task)}".*?\n(def .*?)(?=\n@task\(|\ndef [a-z_]+\(|\Z)', src, re.S)
    return m.group(1) if m else ""


def _deps_of(root, mods, route=""):
    import re
    found = {"pyscf"} if route else set()
    argv = shlex.split(route) if route else []
    for t in argv[1:]:
        for k, lib_ in OPTION_DEPS.items():
            if lib_ and (t == k or t.split(",")[0] == k or (not k.startswith("-") and k in t.split(","))):
                found.add(lib_)
    if argv and argv[0] == "catrina-methods" and len(argv) > 1:
        body = _task_source(root, argv[1])
        for lib_ in THIRD_PARTY:
            if re.search(rf"(from|import)\s+{re.escape(lib_)}\b", body):
                found.add(lib_)
    for m in mods:
        if m in CLI_MODULES:
            continue
        src = (root / "src" / (m.replace(".", "/") + ".py")).read_text(errors="replace")
        for lib_ in THIRD_PARTY:
            if re.search(rf"(?m)^\s*(from|import)\s+{re.escape(lib_)}\b", src):
                found.add(lib_)
    if "pyscf.prop" in found or "pyscf.dispersion" in found or "pyscf.pbc" in found:
        found.add("pyscf")
    return sorted(found)


def repair_needed(x, verdict=None, smoke_state=None):
    if verdict and verdict.startswith("FAILED"):
        return "FAILED on the validation run: fix before anything else"
    if smoke_state and smoke_state.startswith(("FAILED", "timeout", "killed")):
        return f"the route does not run to the end ({smoke_state}): fix the route or the code"
    if smoke_state and smoke_state.startswith("refused"):
        return "the example route is refused on the smoke molecule (stated reason): give a route that runs"
    st, ev = x["status"], x["evidence"]
    if st == "absent":
        return "not implemented: design, implement and validate (or integrate a mature external engine)"
    if ev in ("E0", "E1"):
        return "needs a test against an independent or exact reference"
    if ev == "E2":
        return "only internal identities: needs an independent program or published reference (E3)"
    if st == "partial":
        return "the missing part (see the restrictions) is not implemented"
    if ev == "E3":
        return "for E4: a benchmark campaign over >= 10 systems, sizes and electronic states"
    return "none known (E4)"


def dossier(entries=None, validation=None, smoke=None):
    """One record per atlas entry, as an independent audit asked: code path, command, dependencies,
    restrictions, evidence, reproducible tests, real state on the last validation and smoke runs, repair."""
    from catrina import capabilities
    from catrina.validation_suite import source_root
    entries = entries if entries is not None else A
    root = source_root() or ROOT
    v = {e["item"]: e for e in (validation or {}).get("entries", [])}
    sm = (smoke or {}).get("routes", {})
    gate = {}
    for key, c in capabilities.CAPABILITIES.items():
        gate[c["option"]] = f"accepted: {', '.join(c['methods'])} with {', '.join(c['hamiltonians'])}; {c['reason']}"
    out = []
    for x in entries:
        mods = _modules_of(root, x)
        route_opts = shlex.split(x["route"])[1:] if x["route"] else []
        restr = [x["note"]] if x["note"] else []
        restr += [f"{o}: {gate[o]}" for o in route_opts if o in gate]
        ver = v.get(x["item"], {}).get("verdict")
        sst = sm.get(x["item"], {}).get("state")
        out.append({"family": x["family"], "item": x["item"], "status": x["status"], "evidence": x["evidence"],
                    "evidence_meaning": EVIDENCE[x["evidence"]], "command": x["route"] or None,
                    "code": [str(Path("src") / (m.replace(".", "/") + ".py")) for m in mods],
                    "dependencies": _deps_of(root, mods, x["route"]), "restrictions": restr, "tests": x["tests"],
                    "references": x["refs"], "benchmark": x.get("benchmark"),
                    "validation_verdict": ver, "smoke": sst, "repair": repair_needed(x, ver, sst)})
    return out


def dossier_markdown(d, env=None):
    L = ["# CATRINA capability dossier", "",
         "One record per atlas entry: where the code is, how it is run, what it needs, where it stops, what evidence "
         "it has, the state measured on the last validation run on an installation, and what has to be done.", ""]
    if env:
        L += [f"Measured on: {env.get('catrina')} / {env.get('platform')} / Python {env.get('python')}", ""]
    from collections import Counter
    rep = Counter(r["repair"].split(":")[0] for r in d)
    L += ["## Repairs by kind", ""] + [f"- {k}: {n}" for k, n in rep.most_common()] + [""]
    fam = None
    for r in d:
        if r["family"] != fam:
            fam = r["family"]
            L += [f"## {dict(FAMILIES)[fam]}", ""]
        L += [f"### {r['item']}", "",
              f"- status / evidence: **{r['status']} / {r['evidence']}** ({r['evidence_meaning']})",
              f"- command: `{r['command']}`" if r["command"] else "- command: none",
              f"- code: {', '.join(r['code']) or '-'}", f"- dependencies: {', '.join(r['dependencies']) or '-'}",
              f"- restrictions: {' | '.join(r['restrictions']) or '-'}",
              f"- tests: {', '.join(r['tests']) or 'none'}",
              f"- benchmark: {r['benchmark']['tool']} ({r['benchmark']['systems']} systems; "
              f"{r['benchmark']['statistic']})" if r["benchmark"] else "- benchmark: none",
              f"- measured: validation {r['validation_verdict'] or 'not run'}; smoke {r['smoke'] or 'not run'}",
              f"- repair: {r['repair']}", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
