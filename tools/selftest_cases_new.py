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
        (_c("qed_full_sfx2c", "2 Nuclei, QED, recoil", "SFX2C with QED (Uehling + FG self-energy + WK)",
            ["SCF ENERGY .*converged: True", "(?i)self-energy"]), "! HF SFX2C cc-pVDZ-DK QED\n" + WATER, None),
        (_c("qed_pz_x2c", "2 Nuclei, QED, recoil", "X2C with the Pyykko-Zhao self-energy",
            ["SCF ENERGY .*converged: True"]), "! GHF X2C cc-pVDZ-DK PZSE\n" + WATER, None),
        (_c("geom_freeze_freq", "12 Geometry and vibrations", "optimization + frequencies with a frozen atom",
            ["(?i)imaginary"]), "! HF STO-3G Opt Freq\n%geom\n  freeze 1\nend\n" + WATER, None),
        (_c("bond_n2_aim", "8 Analysis", "N2 bond analysis with the AIMAll property set",
            ["(?i)bond critical point", "(?i)AIMAll property set"]), "! HF 6-31G* BondAnalysis AIMProperties\n" + N2,
         None),
        (_c("bond_n2_scan", "8 Analysis", "N2 dissociation curve, 3 points", ["(?i)scan written"]),
         "! HF 6-31G*\n%geom\n  Scan B 0 1 = 0.9, 1.5, 3\nend\n" + N2, None),
        (_c("current_benzene", "7 Properties", "benzene induced current density and ring current",
            ["(?i)ring current"]), "! RHF STO-3G CurrentDensity\n%current\n  ring 1,2\nend\n" + BENZENE, None),
        (_c("dkh4_water", "1 SCF x Hamiltonian", "RHF with DKH4", ["SCF ENERGY .*converged: True"]),
         "! HF DKH4 cc-pVDZ-DK\n" + WATER, None),
    ],
    "pbh4": [],
}
