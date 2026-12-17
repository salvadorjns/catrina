"""Self-test cases of features added after the 16 Dec 2026 packages (merged with make_selftest.py --add-new).

NEW_CASES[set] = [(manifest entry, card text, {extra file name: text} or None), ...]"""

WATER = """* xyz 0 1
  O   0.000000   0.000000   0.117300
  H   0.000000   0.757200  -0.469200
  H   0.000000  -0.757200  -0.469200
*
"""
N2 = """* xyz 0 1
  N   0.000000   0.000000   0.000000
  N   0.000000   0.000000   1.097700
*
"""
BENZENE = "* xyz 0 1\n" + "".join(
    f"  {s} {x:.6f} {y:.6f} 0.000000\n" for s, x, y in (
        ("C", 1.397, 0.0), ("C", 0.6985, 1.209837), ("C", -0.6985, 1.209837), ("C", -1.397, 0.0),
        ("C", -0.6985, -1.209837), ("C", 0.6985, -1.209837), ("H", 2.481, 0.0), ("H", 1.2405, 2.148609),
        ("H", -1.2405, 2.148609), ("H", -2.481, 0.0), ("H", -1.2405, -2.148609), ("H", 1.2405, -2.148609))) + "*\n"


def _c(cid, cat, title, expect=(), **kw):
    return {"id": cid, "cat": cat, "title": title, "expect": list(expect), **kw}


NEW_CASES = {
    "water": [
        (_c("qed_full_sfx2c", "3 Nuclei, QED, recoil", "SFX2C with QED (Uehling + FG self-energy + WK)",
            ["SCF ENERGY .*converged: True", "(?i)self-energy"]), "! HF SFX2C cc-pVDZ-DK QED\n" + WATER, None),
        (_c("qed_pz_x2c", "3 Nuclei, QED, recoil", "X2C with the Pyykko-Zhao self-energy",
            ["SCF ENERGY .*converged: True"]), "! GHF X2C cc-pVDZ-DK PZSE\n" + WATER, None),
        (_c("geom_freeze_freq", "9 Geometry and vibrations", "optimization + frequencies with a frozen atom",
            ["(?i)imaginary"]), "! HF STO-3G Opt Freq\n%geom\n  freeze 1\nend\n" + WATER, None),
        (_c("bond_n2_aim", "12 Analysis", "N2 bond analysis with the AIMAll property set",
            ["(?i)bond critical point", "(?i)AIMAll property set"]), "! HF 6-31G* BondAnalysis AIMProperties\n" + N2,
         None),
        (_c("bond_n2_scan", "12 Analysis", "N2 dissociation curve, 3 points", ["(?i)scan written"]),
         "! HF 6-31G*\n%geom\n  Scan B 0 1 = 0.9, 1.5, 3\nend\n" + N2, None),
        (_c("current_benzene", "11 Properties", "benzene induced current density and ring current",
            ["(?i)ring current"]), "! RHF STO-3G CurrentDensity\n%current\n  ring 1,2\nend\n" + BENZENE, None),
        (_c("dkh4_water", "1 SCF x Hamiltonian", "RHF with DKH4", ["SCF ENERGY .*converged: True"]),
         "! HF DKH4 cc-pVDZ-DK\n" + WATER, None),
        (_c("dkh5_water", "1 SCF x Hamiltonian", "RHF with DKH5", ["SCF ENERGY .*converged: True"]),
         "! HF DKH5 cc-pVDZ-DK\n" + WATER, None),
        (_c("corr_mp4_family", "7 Correlation", "MP2.5, MP3, MP4(SDQ), MP4 on one reference",
            ["(?i)MP4 .*E\\(corr\\)", "(?i)I_ND"]), "! HF 6-31G MP2.5 MP3 MP4(SDQ) MP4 FrozenCore\n" + WATER, None),
        (_c("corr_cepa_family", "7 Correlation", "CISD+Q, LCCSD, CEPA/1, CEPA/3, ACPF, AQCC, CCD",
            ["(?i)AQCC .*E\\(corr\\)"]), "! HF 6-31G CISD+Q LCCSD CEPA/1 CEPA/3 ACPF AQCC CCD FrozenCore\n" + WATER,
         None),
        (_c("corr_cc_ladder", "7 Correlation", "SCS-MP2, BD(T), CCSDT, CCSDT(Q) (STO-3G)",
            ["(?i)CCSDT\\(Q\\) .*E\\(corr\\)"]), "! HF STO-3G SCS-MP2 BD(T) CCSDT CCSDT(Q)\n" + WATER, None),
        (_c("corr_caspt2_hci", "7 Correlation", "CASSCF(4,4) + NEVPT2 + CASPT2 and heat-bath CI",
            ["(?i)CASPT2 .*E\\(corr\\)", "(?i)HCI .*E\\(corr\\)"]),
         "! HF 6-31G CASSCF(4,4) NEVPT2(4,4) CASPT2(4,4) HCI FrozenCore\n" + WATER, None),
        (_c("corr_x2c_mp4", "7 Correlation", "X2C/GHF MP4 and ACPF (spinors)",
            ["(?i)ACPF .*E\\(corr\\)"]), "! GHF X2C STO-3G MP4 ACPF\n" + WATER, None),
        (_c("dh_b2plyp", "4 Functionals", "double hybrid B2PLYP", ["(?i)double hybrid B2PLYP"]),
         "! RKS B2PLYP cc-pVDZ\n" + WATER, None),
        (_c("recoil_dboc", "3 Nuclei, QED, recoil", "molecular recoil: DBOC of water (STO-3G)", ["(?i)DBOC total"]),
         "! HF STO-3G Recoil\n" + WATER, None),
        (_c("current_plane_cube", "11 Properties", "current density on a plane by 3 points and in a cube",
            ["(?i)flux"]),
         "! RHF STO-3G CurrentDensity\n%current\n  plane points:0,0,1;1,0,1;0,1,1\n  cube 0.5\n  noanimation\nend\n"
         + BENZENE, None),
        (_c("bond_n2_aim_forces", "12 Analysis", "AIMAll optional blocks (Ehrenfest, Feynman, IAS)",
            ["(?i)Ehrenfest"]), "! HF STO-3G BondAnalysis AIMEhrenfest AIMFeynman AIMIAS\n" + N2, None),
        (_c("benchmark_lih_dry", "7 Correlation", "benchmark matrix (dry run): LiH, 4 Hamiltonians",
            ["(?i)benchmark matrix: 4 jobs"]),
         "%benchmark\n  dimer Li,H\n  distances 1.6\n  hamiltonians nr,dkh2,x2c1e,dc\n  methods hf,mp2,ccsd(t)\n"
         "  basis sto-3g\n  contraction contracted\n  workdir bench\n  dryrun true\nend\n", None),
    ],
    "pbh4": [],
}
