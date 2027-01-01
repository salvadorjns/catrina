| method | H2O | H2O+ | OH- | NO | O2 | CH2 | HeH+ | Li- | HBr |
|---|---|---|---|---|---|---|---|---|---|
| R(O)HF | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| R(O)KS-B3LYP | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| UHF | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| R(O)HF-MP2 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| R(O)HF-CCSD(T) | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| UKS-PBE0 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| UHF-CCSD(T) | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| RHF-CASSCF(4,4) | ok | refused | ok | refused | ok | ok | refused | ok | ok |
| sfX2C-UHF-MP2 | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| X2C-GHF | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| DKH2-UKS | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| DHF | ok | ok | ok | ok | ok | ok | ok | ok | ok |

"ok" = status 0 with a final energy; "refused" = a clear message (odd inactive electron count for (4,4) in a doublet,
more active electrons than the molecule has). Nonrelativistic cells checked against PySCF with the same BSE basis
and the Gaussian nuclear model (tools/compat_reference.py), largest |difference| per row (Eh):
R(O)HF 7.9e-12, UHF 7.3e-12, R(O)KS-B3LYP 1.7e-8, UKS-PBE0 1.2e-8, R(O)HF-MP2 2.4e-8, R(O)HF-CCSD(T) 3.0e-9,
UHF-CCSD(T) 5.2e-9. HBr uses cc-pVDZ-DK (dyall-v2z with DHF); relativistic cells are smoke tests only.

Bugs this matrix found and that are fixed in this build:
- rhf/rks with 2S != 0 doubly occupied nelectron // 2 orbitals (the unpaired electron was dropped: H2O+ 1.03 Eh
  too high, silently). Now a native ROHF/ROKS (Roothaan effective Fock, Guest-Saunders), = PySCF to 1e-13 Eh.
- ROHF-CCSD(T) failed in the T1 diagnostic (PySCF runs it as UCCSD); ROHF-CASSCF failed in the MP2-natural-orbital
  start (UMP2 density pair).
- 4c DHF of even-electron open shells (O2, CH2 triplets) converged to the Kramers-paired determinant, 59 and 68 mEh
  above the high-spin state. A spin-polarized start (UHF density in the large-component spinor basis) fixes it.
