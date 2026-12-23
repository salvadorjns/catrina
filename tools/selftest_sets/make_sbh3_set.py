#!/usr/bin/env python3
"""Build the SbH3 validation set for Nibi: every calculation CATRINA offers, as input cards, on stibine.

    python tools/selftest_sets/make_sbh3_set.py          # writes sbh3_cards/<id>/card.cin and sbh3_manifest.json

Molecules (Sb is always atom 1):
    SbH3   C3v, r(Sb-H) = 1.707 A, H-Sb-H = 91.7 deg (experiment), singlet
    SbH3+  the same geometry, doublet (open shells: UHF/UKS, hyperfine, g tensor)
    SbH    r = 1.711 A, X 3Sigma- (triplet): bond scans and benchmark curves

Each case is one card run by `catrina card.cin`; cases that need several programs (wave-function files, catrina-field,
catrina-convert) are a small shell script run.sh that writes the same log format. The manifest says what each case
must produce (expect), which ones CATRINA must refuse with a clear message (error), and the run limit (wall, minutes).
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from catrina import correlation as C  # noqa: E402

CARDS = HERE / "sbh3_cards"
MANIFEST = HERE / "sbh3_manifest.json"

# ------------------------------------------------------------------------------------------- geometries
R, ANG = 1.707, math.radians(91.7)
sb2 = (1 - math.cos(ANG)) / 1.5                       # cos(HSbH) = 1 - 1.5 sin^2(beta)
sinb, cosb = math.sqrt(sb2), math.sqrt(1 - sb2)
SBH3 = [("Sb", 0.0, 0.0, 0.0)] + [
    ("H", R * sinb * math.cos(math.radians(120 * k)), R * sinb * math.sin(math.radians(120 * k)), -R * cosb)
    for k in range(3)]
SBH = [("Sb", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 1.711)]
WATER_ENV = [("O", 0.0, 0.0, 3.60), ("H", 0.0, 0.757, 4.19), ("H", 0.0, -0.757, 4.19)]


def xyz_block(atoms):
    return "".join(f"  {s:<2s} {x:12.6f} {y:12.6f} {z:12.6f}\n" for s, x, y, z in atoms)


def xyz_file(atoms, title):
    return f"{len(atoms)}\n{title}\n" + "".join(f"{s:<2s} {x:14.8f} {y:14.8f} {z:14.8f}\n" for s, x, y, z in atoms)


GEOM = {"n": (SBH3, 0, 1), "c": (SBH3, 1, 2), "d": (SBH, 0, 3)}
BASIS = "x2c-SVPall"           # all-electron, made for X2C, available for Sb and H in every Hamiltonian

CASES = []
FILES = {}


def add(cid, cat, title, route="", blocks="", geom="n", expect=(), wall=360, error=None, gap=None, files=None,
        body=None, cmd=None, extra=None):
    """One case. route: the '!' line; blocks: %blocks; geom n|c|d (or '' when body has its own geometry)."""
    assert cid not in {c["id"] for c in CASES}, cid
    if body is None:
        atoms, q, m = GEOM[geom]
        body = (f"! {route}\n" if route else "") + blocks + f"* xyz {q} {m}\n" + xyz_block(atoms) + "*\n"
    card = f"# CATRINA SbH3 validation {cid}: {title}\n" + body
    case = {"id": cid, "cat": cat, "title": title, "expect": list(expect), "wall": int(wall)}
    if error:
        case["error"] = error
    if gap:
        case["gap"] = gap
    if cmd:
        case["cmd"] = cmd
    if extra:
        case.update(extra)
    CASES.append(case)
    FILES[cid] = {"card.cin": card, **(files or {})}


# =========================================================================================== 01 SCF x Hamiltonian
HAMS = [("nr", "NR"), ("sfx2c", "SFX2C"), ("x2c", "X2C"), ("x2csnso", "X2C-SNSO"), ("dkh1", "DKH1"), ("dkh2", "DKH2"),
        ("dkh3", "DKH3"), ("dkh4", "DKH4"), ("dkh5", "DKH5"), ("zora", "ZORA"), ("zoraso", "ZORA-SO")]
SCALAR = {"nr", "sfx2c", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora"}
for meth, key, xc, g in [("rhf", "RHF", "", "n"), ("rks", "RKS", " PBE0", "n"), ("uhf", "UHF", "", "c"),
                         ("uks", "UKS", " PBE0", "c"), ("ghf", "GHF", "", "n"), ("gks", "GKS", " PBE0", "n"),
                         ("ghfc", "GHF", "", "c"), ("gksc", "GKS", " PBE0", "c")]:
    for h, hk in HAMS:
        if meth in ("rhf", "rks", "uhf", "uks") and h not in SCALAR:
            continue                       # spin-orbit Hamiltonians: generalized (two-component) states only
        add(f"scf_{meth}_{h}", "01 SCF x Hamiltonian", f"{key}{xc} {hk} on SbH3{'+' if g == 'c' else ''}",
            f"{key}{xc} {hk} {BASIS} TightSCF", geom=g, expect=["SCF ENERGY .*converged: True"])
# spin-orbit Hamiltonians on restricted states must be refused or explained
for meth, key, xc in [("rhf", "RHF", ""), ("rks", "RKS", " PBE0")]:
    for h, hk in [("x2c", "X2C"), ("zoraso", "ZORA-SO")]:
        add(f"scf_{meth}_{h}_so", "01 SCF x Hamiltonian", f"{key}{xc} with the spin-orbit {hk} (restricted state)",
            f"{key}{xc} {hk} {BASIS}", gap=r"(?i)(spin.orbit|generalized|ghf|gks|two-component)")

# =========================================================================================== 02 functionals
for xc in ["SVWN", "BLYP", "PBE", "BP86", "revPBE", "B3LYP", "PBE0", "TPSS", "TPSSh", "SCAN", "r2SCAN", "M06-2X",
           "CAM-B3LYP", "wB97X", "wB97X-D", "B97M-V", "HSE06"]:
    k = xc.lower().replace("-", "")
    add(f"xc_{k}_sfx2c", "02 Functionals", f"RKS {xc} sfX2C-1e", f"RKS {xc} SFX2C {BASIS}")
    add(f"xc_{k}_x2c", "02 Functionals", f"GKS {xc} X2C-1e (spin-orbit)", f"GKS {xc} X2C {BASIS}")

# =========================================================================================== 03 four-component
for meth, key in [("dhf", "DHF"), ("dks", "DKS PBE0")]:
    for inter, ik in [("coulomb", ""), ("gaunt", " Gaunt"), ("breit", " Breit")]:
        for nuc, nk in [("gauss", ""), ("point", " PointNucleus"), ("fermi", " Fermi")]:
            add(f"4c_{meth}_{inter}_{nuc}", "03 Four-component", f"{key}{ik}{nk} (Dirac-Coulomb{ik})",
                f"{key} {BASIS}{ik}{nk}", wall=1440, expect=["SCF ENERGY .*converged: True"])
for xc in ["B3LYP", "PBE", "BLYP", "TPSS"]:
    add(f"4c_dks_{xc.lower()}", "03 Four-component", f"DKS {xc}", f"DKS {xc} {BASIS}", wall=1440)
add("4c_dhf_cation", "03 Four-component", "DHF of SbH3+ (Kramers doublet)", f"DHF {BASIS}", geom="c", wall=1440)
add("4c_dks_cation", "03 Four-component", "DKS PBE0 of SbH3+", f"DKS PBE0 {BASIS}", geom="c", wall=1440)
add("4c_dhf_unc", "03 Four-component", "DHF in the decontracted basis", f"DHF {BASIS}:unc", wall=2880)
add("4c_dhf_dyallv2z", "03 Four-component", "DHF dyall-v2z", "DHF dyall-v2z", wall=2880)
add("4c_dhf_sbh", "03 Four-component", "DHF of SbH (triplet)", f"DHF {BASIS}", geom="d", wall=1440)

# =========================================================================================== 04 nucleus, QED, recoil
REFS_QED = [("sfx2c", f"RHF SFX2C {BASIS}"), ("x2c", f"GHF X2C {BASIS}"), ("dhf", f"DHF {BASIS}"),
            ("dhfgaunt", f"DHF Gaunt {BASIS}"), ("dks", f"DKS PBE0 {BASIS}")]
for r, rk in REFS_QED:
    w = 1440 if r.startswith("d") else 360
    for q, qk, t in [("point", "PointNucleus", "point nucleus"), ("fermi", "Fermi", "Fermi nucleus"),
                     ("vp", "VP", "Uehling vacuum polarization"), ("wk", "WK", "Wichmann-Kroll"),
                     ("fgse", "FGSE", "Flambaum-Ginges self-energy"), ("pzse", "PZSE", "Pyykko-Zhao self-energy"),
                     ("qed", "QED", "full QED (VP + WK + SE)"), ("qedfermi", "QED Fermi", "QED with a Fermi nucleus")]:
        add(f"nuc_{r}_{q}", "04 Nucleus, QED, recoil", f"{rk.split(' x2c')[0]}: {t}", f"{rk} {qk}", wall=w)
for r, rk in [("sfx2c", f"RHF SFX2C {BASIS}"), ("dhf", f"DHF {BASIS}")]:
    add(f"nuc_{r}_qed_nomag", "04 Nucleus, QED, recoil", f"{rk.split(' x2c')[0]}: QED without the magnetic SE term",
        rk, blocks="%nucleus\n  qed true\n  magnetic false\nend\n", wall=1440 if r == "dhf" else 360)
    add(f"nuc_{r}_isotope121", "04 Nucleus, QED, recoil", f"{rk.split(' x2c')[0]}: 121Sb nuclear size",
        rk, blocks='%nucleus\n  model fermi\n  masses "Sb=121"\nend\n', wall=1440 if r == "dhf" else 360)
for r, rk in [("nr", f"RHF {BASIS}"), ("sfx2c", f"RHF SFX2C {BASIS}"), ("x2c", f"GHF X2C {BASIS}"),
              ("dhf", f"DHF {BASIS}"), ("uhf", f"UHF SFX2C {BASIS}")]:
    if r == "dhf":
        add(f"recoil_{r}", "04 Nucleus, QED, recoil", "nuclear recoil DHF: not implemented, must be refused",
            f"{rk} Recoil", error=r"(?i)four-component recoil operator is not implemented")
        continue
    add(f"recoil_{r}", "04 Nucleus, QED, recoil", f"nuclear recoil (mass shift, DBOC) {rk.split(' x2c')[0]}",
        f"{rk} Recoil", geom="c" if r == "uhf" else "n", wall=360)

# =========================================================================================== 05 basis sets
BASES = [("x2csvpall", "x2c-SVPall", "RHF SFX2C"), ("x2ctzvpall", "x2c-TZVPall", "RHF SFX2C"),
         ("x2cqzvpall", "x2c-QZVPall", "RHF SFX2C"), ("x2csvpall2c", "x2c-SVPall-2c", "GHF X2C"),
         ("x2ctzvpall2c", "x2c-TZVPall-2c", "GHF X2C"), ("dyallv2z", "dyall-v2z", "GHF X2C"),
         ("dyallv3z", "dyall-v3z", "GHF X2C"), ("dyallae2z", "dyall-ae2z", "GHF X2C"), ("dyallcv2z", "dyall-cv2z", "GHF X2C"),
         ("anorccmb", "ANO-RCC-MB", "RHF DKH2"), ("anorccvdzp", "ANO-RCC-VDZP", "RHF DKH2"),
         ("anorccvtzp", "ANO-RCC-VTZP", "RHF DKH2"), ("anor1", "ANO-R1", "RHF DKH2"), ("anor2", "ANO-R2", "RHF DKH2"),
         ("jorgedzpdkh", "jorge-DZP-DKH", "RHF DKH2"), ("jorgetzpdkh", "jorge-TZP-DKH", "RHF DKH2"),
         ("jorgedzp", "jorge-DZP", "RHF"), ("sto3g", "STO-3G", "RHF"), ("321g", "3-21G", "RHF")]
for k, b, ref in BASES:
    add(f"basis_{k}", "05 Basis sets", f"{ref} {b} (contracted)", f"{ref} {b}")
    add(f"basis_{k}_unc", "05 Basis sets", f"{ref} {b} decontracted", f"{ref} {b}:unc", wall=720)
add("basis_dhf_dyallv3z", "05 Basis sets", "DHF dyall-v3z", "DHF dyall-v3z", wall=4320)
add("basis_dhf_x2ctzvpall", "05 Basis sets", "DHF x2c-TZVPall", "DHF x2c-TZVPall", wall=4320)
add("basis_per_element", "05 Basis sets", "per element: Sb dyall-v2z, H cc-pVDZ", "GHF X2C",
    blocks='%basis\n  Sb "dyall-v2z"\n  H "cc-pVDZ"\nend\n')
add("basis_decontract_kw", "05 Basis sets", "Decontract keyword", f"RHF DKH2 ANO-RCC-VDZP Decontract")
add("basis_newgto", "05 Basis sets", "newgto block for H", f"RHF SFX2C {BASIS}",
    blocks="%basis\n  newgto H\n    S 3\n      1 13.0100 0.019685\n      2 1.9620 0.137977\n      3 0.4446 0.478148\n"
           "    S 1\n      1 0.1220 1.0\n    P 1\n      1 0.7270 1.0\n  end\nend\n")

# =========================================================================================== 06 two-electron integrals
for r, rk, g, w in [("rhf", f"RHF {BASIS}", "n", 360), ("rks", f"RKS PBE0 SFX2C {BASIS}", "n", 360),
                    ("uhf", f"UHF DKH2 {BASIS}", "c", 360), ("ghf", f"GHF X2C {BASIS}", "n", 360),
                    ("gks", f"GKS PBE0 X2C {BASIS}", "n", 360), ("dhf", f"DHF {BASIS}", "n", 1440)]:
    for e, ek in [("exact", "NoRI"), ("cd", "CD"), ("ri", "RIJK")]:
        add(f"eri_{e}_{r}", "06 Two-electron integrals", f"{rk.split(' x2c')[0]} {ek}", f"{rk} {ek}", geom=g, wall=w)

# =========================================================================================== 07 correlation matrix
CORR_REFS = [("rhfnr", "RHF", "n", 8, "rhf"), ("rhfsfx2c", "RHF SFX2C", "n", 8, "rhf"),
             ("rhfdkh2", "RHF DKH2", "n", 8, "rhf"), ("uhfsfx2c", "UHF SFX2C", "c", 7, "uhf"),
             ("ghfx2c", "GHF X2C", "n", 8, "ghf"), ("dhf", "DHF", "n", 8, "dhf"), ("dhfgaunt", "DHF Gaunt", "n", 8, "dhf")]
SINGLE = ["MP2", "SCS-MP2", "SOS-MP2", "MP2.5", "MP3", "MP4(DQ)", "MP4(SDQ)", "MP4", "CISD", "CISD+Q", "QCISD",
          "QCISD(T)", "LCCD", "LCCSD", "CEPA/1", "CEPA/3", "ACPF", "AQCC", "CCD", "CCSD", "CCSD(T)", "BD", "BD(T)",
          "CCSDT", "CCSDT(Q)", "CCSDTQ", "HCI"]
KEYMAP = {"CEPA/1": "cepa(1)", "CEPA/3": "cepa(3)", "BD": "bccd", "BD(T)": "bccd(t)"}
MULTI = ["CASCI", "CASSCF", "NEVPT2", "CASPT2", "MRCISD", "DMRG"]


def slug(m):
    return m.lower().replace("(t)", "_t").replace("(q)", "_q").replace("(", "").replace(")", "").replace("/", "").replace(".", "").replace("+", "q").replace("-", "")


for r, rk, g, ne, kind in CORR_REFS:
    spinor = kind in ("ghf", "dhf")
    w = 4320 if kind == "dhf" else (2880 if spinor else 1440)
    for m in SINGLE:
        mk = KEYMAP.get(m, m.lower())
        ok, why = C.supported(mk, kind)
        cid = f"corr_{r}_{slug(m)}"
        title = f"{m} on {rk} (frozen core)"
        if ok:
            add(cid, "07 Correlation matrix", title, f"{rk} {m} {BASIS} FrozenCore", geom=g,
                wall=4320 if m in ("CCSDTQ", "CCSDT(Q)", "HCI") else w,
                expect=["FINAL CORRELATED ENERGY"])
        else:
            add(cid, "07 Correlation matrix", title + " - must be refused", f"{rk} {m} {BASIS} FrozenCore", geom=g,
                error=r"(?i)(spin-adapted|rhf references|rhf/uhf references|not available|refs? only)")
    no = 14 if spinor else 7
    for m in MULTI:
        # NEVPT2, CASPT2 and MRCISD work in the explicit space of double excitations out of the CAS (spin
        # orbitals or spinors): (8,7) gives 10^8-10^9 determinants for SbH3, so they use (4,4) [(4,8) spinors]
        ne_, no_ = (ne - 4, 8 if spinor else 4) if m in ("NEVPT2", "CASPT2", "MRCISD") else (ne, no)
        add(f"corr_{r}_{m.lower()}", "07 Correlation matrix", f"{m}({ne_},{no_}) on {rk}",
            f"{rk} {m}({ne_},{no_}) {BASIS} FrozenCore", geom=g, wall=w, expect=["FINAL CORRELATED ENERGY"],
            extra={"lower_ok": True} if m in ("CASSCF",) else None)
    add(f"corr_{r}_fci", "07 Correlation matrix", f"FCI on {rk}: too large, must be refused clearly",
        f"{rk} FCI {BASIS} FrozenCore", geom=g, error=r"(?i)(too many|determinant|too large|memory|exceed)")
# options of the correlation step
add("corr_opt_several", "07 Correlation matrix", "several methods on one line (one SCF)",
    f"RHF SFX2C MP2 MP3 CCSD CCSD(T) {BASIS} FrozenCore", wall=1440)
add("corr_opt_nofrozen", "07 Correlation matrix", "CCSD(T) with every electron correlated",
    f"RHF SFX2C CCSD(T) {BASIS} NoFrozenCore", wall=2880)
add("corr_opt_sacasscf", "07 Correlation matrix", "state-averaged CASSCF(8,7), 3 roots",
    f"RHF SFX2C CASSCF(8,7) {BASIS} FrozenCore", blocks="%casscf\n  nroots 3\nend\n", wall=1440,
    extra={"lower_ok": True})
add("corr_opt_casguess", "07 Correlation matrix", "CASSCF with the SCF orbitals only (casguess scf)",
    f"RHF SFX2C CASSCF(8,7) {BASIS} FrozenCore", blocks="%corr\n  casguess scf\nend\n", wall=1440)
add("corr_opt_hcieps", "07 Correlation matrix", "HCI with a tighter selection (hcieps1 1e-5)",
    f"RHF SFX2C HCI {BASIS} FrozenCore", blocks="%corr\n  hcieps1 1e-5\nend\n", wall=4320)
add("corr_opt_bonddim", "07 Correlation matrix", "DMRG(8,7) bond dimension 500",
    f"RHF SFX2C DMRG(8,7) {BASIS} FrozenCore", blocks="%corr\n  bonddim 500\nend\n", wall=1440)
add("corr_opt_methods_block", "07 Correlation matrix", "%corr methods list (ORCA/Gaussian names)",
    f"RHF DKH2 {BASIS}", blocks="%corr\n  methods mp2,mp4,ccsd(t),qcisd(t)\n  frozencore auto\nend\n", wall=1440)
add("corr_opt_sbh_casscf", "07 Correlation matrix", "CASSCF(6,6) of SbH (triplet) and NEVPT2",
    f"RHF SFX2C CASSCF(6,6) NEVPT2(6,6) {BASIS} FrozenCore", geom="d", wall=1440)

# =========================================================================================== 08 natural orbitals, DH
for k, r, g in [("mp2", f"RHF SFX2C MP2 NatOrbs {BASIS}", "n"), ("uno", f"UHF SFX2C UNO {BASIS}", "c")]:
    add(f"natorb_{k}", "08 Natural orbitals, double hybrids", f"natural orbitals: {k.upper()}", r, geom=g)
for k in ("cisd", "ccsd"):
    add(f"natorb_{k}", "08 Natural orbitals, double hybrids", f"natural orbitals: {k.upper()}",
        f"RHF SFX2C {BASIS} FrozenCore", blocks=f"%natorbs\n  kind {k}\nend\n", wall=1440)
for dh in ["B2PLYP", "B2GP-PLYP", "mPW2PLYP", "PBE0-DH", "PBE-QIDH"]:
    for h, hk in [("nr", "NR"), ("sfx2c", "SFX2C")]:
        add(f"dh_{slug(dh)}_{h}", "08 Natural orbitals, double hybrids", f"double hybrid {dh} {hk}",
            f"RKS {dh} {hk} {BASIS}")

# =========================================================================================== 09 properties
PROP_REFS = [("rhf", f"RHF {BASIS}", "n", 360), ("rks", f"RKS PBE0 SFX2C {BASIS}", "n", 360),
             ("uhf", f"UHF DKH2 {BASIS}", "c", 360), ("ghf", f"GHF X2C {BASIS}", "n", 720),
             ("gks", f"GKS PBE0 X2C {BASIS}", "n", 720), ("dhf", f"DHF {BASIS}", "n", 2880),
             ("dks", f"DKS PBE0 {BASIS}", "n", 2880)]
for r, rk, g, w in PROP_REFS:
    add(f"prop_polar_{r}", "09 Properties", f"polarizability {rk.split(' x2c')[0]}", f"{rk} Polar", geom=g, wall=w,
        expect=["json:1:polarizability_au"])
    add(f"prop_efg_{r}", "09 Properties", f"electric field gradients {rk.split(' x2c')[0]}", f"{rk} EFG", geom=g,
        wall=w, expect=["json:1:efg"])
for r, rk in [("rhf", f"RHF {BASIS}"), ("rks", f"RKS PBE0 {BASIS}")]:
    add(f"prop_nmr_{r}", "09 Properties", f"GIAO NMR shieldings {rk.split(' x2c')[0]}", f"{rk} NMR",
        expect=["json:1:nmr_shielding_ppm"])
add("prop_nics_points", "09 Properties", "NICS at bond midpoints, the Sb lone pair and below the H3 plane",
    f"RHF {BASIS}", blocks="%nics\n  atoms 1,2\n  points 0,0,1.0\n  points 0,0,-1.6\nend\n", expect=["json:1:nics"])
add("prop_nics_plane", "09 Properties", "NICS_zz map on the H3 plane, 1 A below",
    f"RHF {BASIS}", blocks="%nics\n  plane atoms:2,3,4\n  height 1.0\n  size 4\n  gridpoints 31\nend\n",
    expect=["json:1:nics_plane"], wall=720)
add("prop_magnetizability", "09 Properties", "GIAO magnetizability (RHF)", f"RHF {BASIS} Magnetizability",
    expect=["json:1:magnetizability_au"])
add("prop_magnetizability_rks", "09 Properties", "GIAO magnetizability (RKS PBE0)", f"RKS PBE0 {BASIS} Magnetizability",
    expect=["json:1:magnetizability_au"])
add("prop_ssc", "09 Properties", "NMR spin-spin couplings J(Sb,H), J(H,H)", f"RHF {BASIS}",
    blocks="%eprnmr\n  ssc all\nend\n", expect=["json:1:spin_spin_couplings"], wall=720)
add("prop_hyperfine_uhf", "09 Properties", "hyperfine tensors of SbH3+ (UHF, nonrelativistic)", f"UHF {BASIS}",
    blocks='%eprnmr\n  hyperfine "1,2"\nend\n', geom="c", expect=["json:1:hyperfine_nr"])
add("prop_hyperfine_uks", "09 Properties", "hyperfine tensors of SbH3+ (UKS PBE0)", f"UKS PBE0 {BASIS}",
    blocks='%eprnmr\n  hyperfine "1,2"\nend\n', geom="c", expect=["json:1:hyperfine_nr"])
add("prop_hyperfine_dhf", "09 Properties", "four-component hyperfine tensors of SbH3+", f"DHF {BASIS}",
    blocks='%epr\n  hyperfine "1,2"\nend\n', geom="c", wall=2880)
add("prop_gtensor_dhf", "09 Properties", "four-component g tensor of SbH3+ (DHF)", f"DHF {BASIS} GTensor", geom="c",
    wall=2880, expect=["json:1:g_tensor"])
add("prop_gtensor_dks", "09 Properties", "four-component g tensor of SbH3+ (DKS PBE0)", f"DKS PBE0 {BASIS} GTensor",
    geom="c", wall=2880, expect=["json:1:g_tensor"])
add("prop_pauli", "09 Properties", "first-order Pauli corrections", f"RHF {BASIS} Pauli")
add("prop_field_nr", "09 Properties", "SbH3 in an electric field (RHF)", f"RHF {BASIS}",
    blocks='%elprop\n  field "0,0,0.002"\nend\n')
add("prop_field_x2c", "09 Properties", "SbH3 in an electric field (GHF X2C)", f"GHF X2C {BASIS}",
    blocks='%elprop\n  field "0,0,0.002"\nend\n', wall=720)
add("prop_field_dhf", "09 Properties", "SbH3 in an electric field (DHF)", f"DHF {BASIS}",
    blocks='%elprop\n  field "0,0,0.002"\nend\n', wall=2880)

# =========================================================================================== 10 environment
for r, rk in [("rks", f"RKS PBE0 {BASIS}"), ("dkh2", f"RHF DKH2 {BASIS}"), ("x2c", f"GHF X2C {BASIS}")]:
    for m, mk in [("cpcm", "C-PCM"), ("cosmo", "COSMO"), ("iefpcm", "IEF-PCM"), ("ssvpe", "SS(V)PE")]:
        add(f"env_{m}_{r}", "10 Environment", f"{mk} water, {rk.split(' x2c')[0]}", rk,
            blocks=f"%cpcm\n  model {mk}\n  solvent water\nend\n", wall=720)
add("env_cpcm_keyword", "10 Environment", "CPCM(acetonitrile) keyword", f"RHF SFX2C {BASIS} CPCM(acetonitrile)")
add("env_cpcm_epsilon", "10 Environment", "C-PCM with epsilon 4.8", f"RHF SFX2C {BASIS}",
    blocks="%cpcm\n  epsilon 4.8\nend\n")
PC = "-0.8340 0.0 0.0 3.60\n0.4170 0.0 0.757 4.19\n0.4170 0.0 -0.757 4.19\n"
for r, rk in [("rhf", f"RHF SFX2C {BASIS}"), ("x2c", f"GHF X2C {BASIS}"), ("dhf", f"DHF {BASIS}")]:
    add(f"env_charges_{r}", "10 Environment", f"TIP3P point charges, {rk.split(' x2c')[0]}", rk,
        blocks='%pointcharges "charges.pc"\n', files={"charges.pc": PC}, wall=2880 if r == "dhf" else 360)
add("env_fde", "10 Environment", "frozen-density embedding: SbH3 in the field of a water molecule",
    f"RKS PBE0 SFX2C {BASIS}", blocks='%fde\n  environment "water.xyz"\nend\n',
    files={"water.xyz": xyz_file(WATER_ENV, "water environment")})
add("env_fde_freezethaw", "10 Environment", "FDE freeze-and-thaw", f"RKS PBE0 SFX2C {BASIS}",
    blocks='%fde\n  environment "water.xyz"\n  freezethaw true\nend\n',
    files={"water.xyz": xyz_file(WATER_ENV, "water environment")}, wall=720)

# =========================================================================================== 11 excited states
for k, r, g in [("tdrks", f"RKS PBE0 {BASIS} TD(6)", "n"), ("tdrks_sfx2c", f"RKS PBE0 SFX2C {BASIS} TD(6)", "n"),
                ("tda", f"RKS PBE0 SFX2C {BASIS} TDA(6)", "n"), ("cis", f"RHF SFX2C {BASIS} CIS(6)", "n"),
                ("tdhf", f"RHF SFX2C {BASIS} TD(6)", "n"), ("tduks", f"UKS PBE0 SFX2C {BASIS} TD(6)", "c"),
                ("tdghf_x2c", f"GHF X2C {BASIS} TD(6)", "n"), ("tdgks_x2c", f"GKS PBE0 X2C {BASIS} TD(6)", "n"),
                ("tdgks_zoraso", f"GKS PBE0 ZORA-SO {BASIS} TD(6)", "n")]:
    add(f"td_{k}", "11 Excited states", r.replace(f" {BASIS}", ""), r, geom=g, wall=720)
add("td_triplets", "11 Excited states", "TDDFT triplets", f"RKS PBE0 SFX2C {BASIS}",
    blocks="%tddft\n  nroots 6\n  triplets true\nend\n", wall=720)
add("td_fwhm", "11 Excited states", "UV-Vis spectrum, 12 states, FWHM 0.3 eV", f"RKS B3LYP SFX2C {BASIS}",
    blocks="%tddft\n  nroots 12\n  fwhm 0.3\nend\n", wall=720)

# =========================================================================================== 12 geometry
for k, r, g, w in [("rhf_nr", f"RHF {BASIS} Opt", "n", 720), ("rks_sfx2c", f"RKS PBE0 SFX2C {BASIS} Opt", "n", 720),
                   ("rhf_dkh2", f"RHF DKH2 {BASIS} Opt", "n", 720), ("rks_zora", f"RKS PBE0 ZORA {BASIS} Opt", "n", 720),
                   ("ghf_x2c", f"GHF X2C {BASIS} Opt", "n", 1440), ("gks_x2c", f"GKS PBE0 X2C {BASIS} Opt", "n", 1440),
                   ("uks_cation", f"UKS PBE0 SFX2C {BASIS} Opt Freq", "c", 1440),
                   ("dhf", f"DHF {BASIS} Opt", "n", 5760)]:
    add(f"geom_opt_{k}", "12 Geometry and vibrations", r.replace(f" {BASIS}", ""), r, geom=g, wall=w)
for k, r, w in [("rks_sfx2c", f"RKS PBE0 SFX2C {BASIS} Opt Freq", 1440), ("ghf_x2c", f"GHF X2C {BASIS} Freq", 2880),
                ("dhf", f"DHF {BASIS} Freq", 7200)]:
    add(f"geom_freq_{k}", "12 Geometry and vibrations", r.replace(f" {BASIS}", ""), r, wall=w)
add("geom_raman", "12 Geometry and vibrations", "IR and Raman (RHF SFX2C)", f"RHF SFX2C {BASIS} Freq Raman", wall=1440)
add("geom_isotopes", "12 Geometry and vibrations", "frequencies of SbD3 (isotopes)", f"RKS PBE0 SFX2C {BASIS} Freq",
    blocks='%freq\n  isotopes "2=2,3=2,4=2"\nend\n', wall=1440)
add("geom_thermo", "12 Geometry and vibrations", "thermochemistry at 373 K, 2 atm, sigma 3",
    f"RKS PBE0 SFX2C {BASIS} Freq", blocks="%freq\n  temp 373.15\n  pressure 2\n  symmetrynumber 3\nend\n",
    wall=1440)
add("geom_freeze", "12 Geometry and vibrations", "optimization with Sb frozen, then frequencies",
    f"RKS PBE0 SFX2C {BASIS} Opt Freq", blocks="%geom\n  freeze 1\nend\n", wall=1440)
add("geom_scan_sbh", "12 Geometry and vibrations", "Sb-H scan of SbH (1.5 to 3.0 A, 7 points)",
    f"RHF SFX2C {BASIS}", blocks="%geom\n  Scan B 0 1 = 1.5, 3.0, 7\nend\n", geom="d", wall=720)

# =========================================================================================== 13 dynamics
for t in ("bussi", "berendsen"):
    add(f"md_{t}", "13 Dynamics", f"BOMD 20 steps, {t} thermostat 300 K (RKS sfX2C)", f"RKS PBE0 SFX2C {BASIS}",
        blocks=f"%md\n  steps 20\n  dt 10\n  temperature 300\n  thermostat {t}\nend\n", wall=1440)
add("md_nve", "13 Dynamics", "BOMD 20 steps NVE (RHF sfX2C)", f"RHF SFX2C {BASIS}",
    blocks="%md\n  steps 20\n  dt 10\nend\n", wall=1440)
add("md_x2c", "13 Dynamics", "BOMD 10 steps with spin-orbit (GHF X2C)", f"GHF X2C {BASIS}",
    blocks="%md\n  steps 10\n  dt 10\nend\n", wall=2880)

# =========================================================================================== 14 bonding analysis
for k, r in [("rhf_nr", f"RHF {BASIS}"), ("rhf_sfx2c", f"RHF SFX2C {BASIS}"), ("ghf_x2c", f"GHF X2C {BASIS}")]:
    add(f"ana_ibo_{k}", "14 Bonding analysis", f"IAO charges and IBOs ({r.split(' x2c')[0]})", f"{r} IBO")
for k, r in [("rks_nr", f"RKS PBE0 {BASIS}"), ("rks_sfx2c", f"RKS PBE0 SFX2C {BASIS}"), ("dhf", f"DHF {BASIS}")]:
    add(f"ana_elf_{k}", "14 Bonding analysis", f"ELF basins ({r.split(' x2c')[0]})", f"{r} ELF",
        wall=2880 if k == "dhf" else 720)
for k, r in [("rks_nr", f"RKS PBE0 {BASIS}"), ("rks_sfx2c", f"RKS PBE0 SFX2C {BASIS}"), ("ghf_x2c", f"GHF X2C {BASIS}")]:
    add(f"ana_fukui_{k}", "14 Bonding analysis", f"Fukui functions ({r.split(' x2c')[0]})", f"{r} Fukui", wall=1440)
for k, r in [("nr", f"HF {BASIS}"), ("sfx2c", f"HF SFX2C {BASIS}"), ("x2c", f"GHF X2C {BASIS}")]:
    add(f"bond_aim_{k}", "14 Bonding analysis", f"Sb-H bond analysis with AIM properties ({k})",
        f"{r} BondAnalysis AIMProperties", wall=1440)
add("bond_aim_forces", "14 Bonding analysis", "AIM Ehrenfest, Feynman, IAS, IDS of Sb-H",
    f"HF SFX2C {BASIS} BondAnalysis AIMEhrenfest AIMFeynman AIMIAS AIMIDS", wall=2880)
add("bond_aim_all", "14 Bonding analysis", "every AIMAll-type property of Sb-H", f"HF SFX2C {BASIS} BondAnalysis AIMAll",
    wall=2880)
add("bond_block_scan", "14 Bonding analysis", "%bond: Sb-H scan with AIM at every point", f"HF SFX2C {BASIS}",
    blocks="%bond\n  atoms 1 2\n  scan 1,2,1.5,2.7,5\n  aim true\nend\n", geom="d", wall=2880)

# =========================================================================================== 15 IQA
for k, r, blk, g in [("qtaim_rhf", f"RHF {BASIS} IQA", "", "n"), ("becke_rhf", f"RHF {BASIS}",
                      "%iqa\n  partition becke\nend\n", "n"), ("qtaim_rks", f"RKS PBE0 {BASIS} IQA", "", "n"),
                     ("qtaim_uhf", f"UHF {BASIS} IQA", "", "c"), ("fine", f"RHF {BASIS}", "%iqa\n  grid fine\nend\n", "n"),
                     ("mp2", f"RHF {BASIS}", "%iqa\n  wavefunction mp2\nend\n", "n"),
                     ("ccsd", f"RHF {BASIS}", "%iqa\n  wavefunction ccsd\nend\n", "n"),
                     ("casscf", f"RHF {BASIS}", "%iqa\n  wavefunction casscf\n  cas 8,7\nend\n", "n")]:
    add(f"iqa_{k}", "15 IQA", f"interacting quantum atoms: {k}", r, blocks=blk, geom=g, wall=2880)
add("iqa_rel_refused", "15 IQA", "IQA with sfX2C must be refused clearly", f"RHF SFX2C {BASIS} IQA",
    error=r"(?i)relativistic IQA is not implemented")

# =========================================================================================== 16 QTAIM engine
for k, r in [("rhf_nr", f"RHF {BASIS}"), ("rks_nr", f"RKS PBE0 {BASIS}"), ("rhf_sfx2c", f"RHF SFX2C {BASIS}"),
             ("rhf_dkh2", f"RHF DKH2 {BASIS}"), ("rhf_zora", f"RHF ZORA {BASIS}"), ("ghf_x2c", f"GHF X2C {BASIS}"),
             ("gks_x2c", f"GKS PBE0 X2C {BASIS}"), ("dhf", f"DHF {BASIS}"), ("dhf_gaunt", f"DHF Gaunt {BASIS}"),
             ("dhf_breit", f"DHF Breit {BASIS}"), ("dks", f"DKS PBE0 {BASIS}"), ("dhf_qed", f"DHF {BASIS} QED Fermi"),
             ("uhf_cation", f"UHF SFX2C {BASIS}"), ("dhf_cation", f"DHF {BASIS}")]:
    add(f"qtaim_{k}", "16 Relativistic QTAIM", f"QTAIM of {r.split(' x2c')[0]}", f"{r} QTAIM",
        geom="c" if "cation" in k else "n", wall=4320, expect=["QTAIM"])
for i in ("proaim", "promega1", "promega5"):
    add(f"qtaim_int_{i}", "16 Relativistic QTAIM", f"QTAIM integration {i}", f"RHF SFX2C {BASIS} QTAIM",
        blocks=f"%qtaim\n  integration {i}\nend\n", wall=4320)
for c_, extra in [("gmp2", ""), ("gccsd", ""), ("gccsd_t", ""), ("casscf", "  cas 8,14\n"), ("gcisd", "")]:
    add(f"qtaim_corr_{c_}", "16 Relativistic QTAIM", f"QTAIM of the correlated {c_} density (DHF reference)",
        f"DHF {BASIS} QTAIM", blocks=f"%qtaim\n  correlated {c_}\n{extra}end\n", wall=7200)
add("qtaim_cubes", "16 Relativistic QTAIM", "QTAIM with cube files of rho and the Laplacian", f"DHF {BASIS} QTAIM",
    blocks="%qtaim\n  cubes rho,laplacian\nend\n", wall=4320)
add("qtaim_laplacian_cps", "16 Relativistic QTAIM", "QTAIM with the Laplacian critical points of every atom",
    f"DHF {BASIS} QTAIM", blocks="%qtaim\n  laplacian all\nend\n", wall=4320)
add("qtaim_quality_fine", "16 Relativistic QTAIM", "QTAIM with the fine quality preset", f"RHF SFX2C {BASIS} QTAIM",
    blocks="%qtaim\n  quality fine\nend\n", wall=4320)
add("qtaim_planes", "16 Relativistic QTAIM", "QTAIM maps in the Sb-H-H and H3 planes, Laplacian maps, basins filled",
    f"DHF {BASIS} QTAIM", blocks="%qtaim\n  planes 1,2,3;2,3,4\n  plane atoms:1,2,3\n  laplacian-maps\n"
                                 "  qtaim-plane-fill-basins\nend\n", wall=4320)
add("qtaim_topology_only", "16 Relativistic QTAIM", "topology only (critical points, graph, maps; no integration)",
    f"GHF X2C {BASIS} QTAIM", blocks="%qtaim\n  quality topology\n  planes auto\nend\n", wall=2880)
add("qtaim_wfx_export", "16 Relativistic QTAIM", "QTAIM plus WFX export of the 4c density", f"DHF {BASIS} QTAIM",
    blocks="%qtaim\n  --wfx-export\nend\n", wall=4320)
add("qtaim_states", "16 Relativistic QTAIM", "QTAIM of several SCF states in one run", f"DHF {BASIS} QTAIM",
    blocks="%qtaim\n  states rhf,rks/pbe0\nend\n", wall=7200)

# =========================================================================================== 17 current density, planes, cubes
for k, blk, r, g in [
        ("plane_h3", "  plane atoms:2,3,4\n  height 1.0\n  noanimation\n", f"RHF {BASIS}", "n"),
        ("plane_points", "  plane points:0,0,0.6;1,0,0.6;0,1,0.6\n  size 8\n  points 81\n  noanimation\n", f"RHF {BASIS}", "n"),
        ("plane_vectors", "  plane vectors:0,0,0;1,0,0;0,0,1\n  noanimation\n", f"RHF {BASIS}", "n"),
        ("cube", "  plane atoms:2,3,4\n  cube 0.4\n  noanimation\n", f"RHF {BASIS}", "n"),
        ("field_x", "  plane vectors:0,0,0;1,0,0;0,0,1\n  field 1,0,0\n  noanimation\n", f"RHF {BASIS}", "n"),
        ("bond_current", "  ring 1,2\n  noanimation\n", f"RHF {BASIS}", "n"),
        ("animation", "  plane atoms:2,3,4\n", f"RHF {BASIS}", "n"),
        ("rks", "  plane atoms:2,3,4\n  noanimation\n", f"RKS PBE0 {BASIS}", "n"),
        ("uhf_cation", "  plane atoms:2,3,4\n  noanimation\n", f"UHF {BASIS}", "c"),
        ("uks_cation", "  plane atoms:2,3,4\n  noanimation\n", f"UKS PBE0 {BASIS}", "c"),
        ("rel_sfx2c", "  plane atoms:2,3,4\n  relativistic true\n  noanimation\n", f"RHF SFX2C {BASIS}", "n"),
        ("rel_dkh2", "  plane atoms:2,3,4\n  relativistic true\n  noanimation\n", f"RHF DKH2 {BASIS}", "n"),
        ("rel_cube", "  plane atoms:2,3,4\n  relativistic true\n  cube 0.4\n  noanimation\n", f"RKS PBE0 SFX2C {BASIS}", "n")]:
    add(f"current_{k}", "17 Currents, planes, cubes", f"induced current density: {k}", f"{r} CurrentDensity",
        blocks=f"%current\n{blk}end\n", geom=g, wall=1440)
add("current_ghf_refused", "17 Currents, planes, cubes", "current density on GHF X2C: must be refused clearly",
    f"GHF X2C {BASIS} CurrentDensity", blocks="%current\n  plane atoms:2,3,4\nend\n",
    error=r"(?i)(spin.orbit|four-component|not implemented|GHF)")


# =========================================================================================== 18 wave-function files (scripts)
def script(cid, title, steps, wall=720, files=None):
    """A case made of several programs: run.sh writes card.log in the job-log format check.py reads."""
    lines = ["#!/bin/bash", "# " + title, "set -u", "ok=1", "n=0", ""]
    lines.append('step() { n=$((n+1)); out="step$n.out"; echo "\\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; '
                 't1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\\n" "$rc" '
                 '"$(awk -v a="$t0" -v b="$t1" \'BEGIN{print b-a}\')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; '
                 '[ $rc -eq 0 ] || ok=0; return 0; }')
    lines.append("")
    lines += steps
    lines += ["", 'ls -la > files.txt',
              'if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; '
              'else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi', ""]
    body = "# this case is the script run.sh (several programs); the card only holds the geometry\n"
    f = {"run.sh": "\n".join(lines), "sbh3.xyz": xyz_file(SBH3, "SbH3, C3v, experimental geometry"),
         "sbh3_cation.xyz": xyz_file(SBH3, "SbH3+ charge=1 mult=2"), **(files or {})}
    add(cid, "18 Wave-function files", title, body=body, cmd="bash run.sh > card.log 2> card.err", wall=wall, files=f)


PROPS = "rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp,mo:homo,mo:lumo"
script("wfn_export_and_maps", "SCF -> WFX/WFN -> planes, cubes and points of every property, in every format", [
    f"step catrina-scf sbh3.xyz --method rhf --hamiltonian sfx2c1e --basis {BASIS} --wfx --outdir .",
    "step test -s sbh3_rhf.wfx", "step test -s sbh3_rhf.wfn",
    f"step catrina-field plane sbh3_rhf.wfx --plane atoms:1,2,3 --props {PROPS} --points 121 "
    "--formats npz,csv,vtk,vts,cube,dat -o wfx",
    f"step catrina-field plane sbh3_rhf.wfn --plane atoms:2,3,4 --height -0.5 --props rho,lap,elf -o wfn",
    "step catrina-field cube sbh3_rhf.wfx --props rho,elf,esp,mo:homo --spacing 0.25 --formats cube,vti,vtk,dx,xsf,npz -o wfx",
    f"step catrina-field points sbh3_rhf.wfx --at '0,0,0;0,0,1.0;0.5,0.5,-0.5' --props {PROPS} --json points.json",
    "step catrina-field points sbh3_scf.molden --at '0,0,1.0' --props rho,lap,elf",
    "step catrina-field integrate wfx_grid_rho.cube", "step catrina-field stats wfx_grid_elf.cube",
    "step catrina-field calc 'A - B' A=wfx_grid_rho.cube B=wfx_grid_elf.cube -o diff.cube",
    "step catrina-field convert wfx_grid_rho.cube --to vti -o rho_conv",
    "step catrina-field convert wfx_grid_rho.cube --to dx -o rho_conv",
    "step catrina-field convert wfx_grid_rho.cube --to xsf -o rho_conv",
    "step catrina-field convert wfx_plane.cplane.npz --to vts --prop rho -o plane_conv",
    "step catrina-convert sbh3_rhf.wfx --xyz back.xyz --molden back.molden --container back.json",
    "step catrina-geom sbh3_rhf.wfx"])
script("wfn_open_shell", "UHF SbH3+ -> WFX -> spin density on a plane and a cube", [
    f"step catrina-scf sbh3_cation.xyz --method uhf --hamiltonian sfx2c1e --basis {BASIS} --wfx --outdir .",
    "step catrina-field plane sbh3_cation_uhf.wfx --plane atoms:1,2,3 --props rho,spin,elf,lol -o open",
    "step catrina-field cube sbh3_cation_uhf.wfx --props spin --spacing 0.3 --formats cube,vti -o open"])
script("wfn_giao_from_wfx", "WFX file -> CATRINA computes the GIAO response the file lacks (shieldings, NICS, currents)", [
    f"step catrina-scf sbh3.xyz --method rhf --basis {BASIS} --wfx --outdir .",
    "step catrina-scf sbh3_rhf.wfx --basis file --method rhf --nmr --nics 'atoms:1,2|points:0,0,1' "
    "--nics-plane atoms:2,3,4 --nics-points 21 --current-density --current-plane atoms:2,3,4 "
    "--no-current-animation --outdir giao"], wall=1440)
script("wfn_noscf", "WFX file used as it is: IBO, natural orbitals, export (no new SCF)", [
    f"step catrina-scf sbh3.xyz --method rhf --hamiltonian sfx2c1e --basis {BASIS} --wfx --outdir .",
    "step catrina-scf sbh3_rhf.wfx --basis file --method rhf --no-scf --ibo --wfx --outdir noscf"])
script("wfn_molden_roundtrip", "Molden file of CATRINA -> starting guess and properties", [
    f"step catrina-scf sbh3.xyz --method rks --xc pbe0 --basis {BASIS} --outdir a",
    f"step catrina-scf a/sbh3_scf.molden --method rks --xc pbe0 --basis {BASIS} --outdir b",
    "step catrina-field plane a/sbh3_scf.molden --props rho,elf --points 61 -o molden"])
script("wfn_4c_wfx", "four-component QTAIM -> WFX of the density -> planes and cubes from it", [
    f"step catrina-engine sbh3.xyz --basis {BASIS} --wfx-export --wfx-output sbh3_4c.wfx",
    "step catrina-field plane sbh3_4c.wfx --plane atoms:1,2,3 --props rho,lap,elf -o w4c",
    "step catrina-field cube sbh3_4c.wfx --props rho --spacing 0.3 -o w4c"], wall=4320)

# =========================================================================================== 19 coordinate formats
ZMAT = ("Sb\nH 1 rsh\nH 1 rsh 2 a\nH 1 rsh 2 a 3 d\n\nrsh 1.707\na 91.7\nd {d:.4f}\n")
# dihedral H4-Sb-H2-H3 of a C3v pyramid with HSbH = 91.7 deg
v = [(x, y, z) for _, x, y, z in SBH3]


def dihedral(p0, p1, p2, p3):
    import numpy as np
    p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    vv = b0 - b0 @ b1n * b1n
    w = b2 - b2 @ b1n * b1n
    return math.degrees(math.atan2(np.cross(b1n, vv) @ w, vv @ w))


ZM = ZMAT.format(d=dihedral(v[3], v[0], v[1], v[2]))
for k, name, text in [
        ("xyz", "sbh3.xyz", xyz_file(SBH3, "SbH3")),
        ("zmat", "sbh3.zmat", ZM),
        ("gjf", "sbh3.gjf", "%chk=sbh3\n# HF/3-21G\n\nSbH3\n\n0 1\n" + ZM.split("\n\n")[0] + "\n\n" + ZM.split("\n\n")[1] + "\n"),
        ("mol", "sbh3.mol", "SbH3\n  CATRINA\n\n  4  3  0  0  0  0  0  0  0  0999 V2000\n" + "".join(
            f"{x:10.4f}{y:10.4f}{z:10.4f} {s:<3s} 0  0  0  0  0  0  0  0  0  0  0  0\n" for s, x, y, z in SBH3)
         + "  1  2  1  0\n  1  3  1  0\n  1  4  1  0\nM  END\n"),
        ("pdb", "sbh3.pdb", "".join(f"HETATM{i + 1:5d} {s:<4s} SBH A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {s:>2s}\n"
                                     for i, (s, x, y, z) in enumerate(SBH3)) + "END\n"),
        ("orcazmat", "sbh3.inp", "! HF\n*int 0 1\nSb 0 0 0 0.0 0.0 0.0\nH 1 0 0 1.707 0.0 0.0\nH 1 2 0 1.707 91.7 0.0\n"
                                 "H 1 2 3 1.707 91.7 %.4f\n*\n" % dihedral(v[3], v[0], v[1], v[2])),
        ("poscar", "POSCAR", "SbH3 in a box\n1.0\n15 0 0\n0 15 0\n0 0 15\nSb H\n1 3\nCartesian\n" + "".join(
            f"{x + 7.5:.6f} {y + 7.5:.6f} {z + 7.5:.6f}\n" for _, x, y, z in SBH3)),
        ("cml", "sbh3.cml", "<molecule><atomArray>" + "".join(
            f'<atom id="a{i + 1}" elementType="{s}" x3="{x:.6f}" y3="{y:.6f}" z3="{z:.6f}"/>' for i, (s, x, y, z) in enumerate(SBH3))
         + "</atomArray></molecule>\n")]:
    add(f"coord_{k}", "19 Input cards and coordinate formats", f"geometry from {name}", body=(
        f"! RHF SFX2C {BASIS}\n* xyzfile 0 1 {name}\n"), files={name: text})
add("coord_smiles", "19 Input cards and coordinate formats", "geometry from SMILES [SbH3]",
    body=f"! RHF SFX2C {BASIS}\n* smiles 0 1 [SbH3]\n")
atoms = xyz_block(SBH3)
add("card_chain", "19 Input cards and coordinate formats", "3 chained steps: PBE0 Opt -> CCSD(T)/sfX2C -> QTAIM/DHF",
    body=f"! RKS PBE0 SFX2C {BASIS} Opt\n* xyz 0 1\n{atoms}*\n\n$new_job\n! RHF SFX2C CCSD(T) {BASIS} FrozenCore\n* read\n\n"
         f"$new_job\n! DHF {BASIS} QTAIM\n* read\n", wall=7200)
add("card_link1", "19 Input cards and coordinate formats", "--Link1-- separator",
    body=f"! RHF {BASIS}\n* xyz 0 1\n{atoms}*\n--Link1--\n! RKS PBE0 SFX2C {BASIS}\n* read\n")
add("card_charge_change", "19 Input cards and coordinate formats", "read the geometry with another charge",
    body=f"! RHF SFX2C {BASIS}\n* xyz 0 1\n{atoms}*\n$new_job\n! UHF SFX2C {BASIS}\n* read 1 2\n")
add("card_moinp", "19 Input cards and coordinate formats", "%moinp restart from the previous checkpoint",
    body=f"! RHF SFX2C {BASIS}\n* xyz 0 1\n{atoms}*\n$new_job\n! RHF SFX2C x2c-TZVPall\n"
         f'%moinp "card_step1_rhf.cchk"\n* read\n')
add("card_miniprint", "19 Input cards and coordinate formats", "MiniPrint", f"RHF SFX2C {BASIS} MiniPrint")
add("card_pal_maxcore", "19 Input cards and coordinate formats", "%pal and %maxcore", f"RHF SFX2C {BASIS}",
    blocks="%pal nprocs 8 end\n%maxcore 16000\n")
add("card_options", "19 Input cards and coordinate formats", "%options block (any catrina-scf option)",
    f"RHF SFX2C {BASIS}", blocks="%options\n  --max-iter 300 --conv 1e-11\nend\n")
add("card_scf_block", "19 Input cards and coordinate formats", "%scf block (hamiltonian, nucleus, eri, grid)", "RKS PBE0",
    blocks=f'%basis\n  basis "{BASIS}"\nend\n%scf\n  hamiltonian dkh3\n  nucleus fermi\n  eri cd\n  grid 4\n  maxiter 200\nend\n')
add("card_filebasis", "19 Input cards and coordinate formats", "WFX file with filebasis, NMR, WFX export",
    body=f"! RHF SFX2C {BASIS} WFX\n* xyz 0 1\n{atoms}*\n$new_job\n! RHF filebasis NMR Magnetizability WFX\n"
         "* xyzfile 0 1 card_step1_rhf.wfx\n", extra={"check": False})
add("card_check_only", "19 Input cards and coordinate formats", "catrina-job --check (no calculation)",
    f"DHF Gaunt {BASIS} QED CCSD(T) QTAIM", cmd="catrina-job --check card.cin > card.log 2> card.err")
add("card_usr1_limit", "19 Input cards and coordinate formats",
    "a run that hits its time limit: CATRINA saves its checkpoints and stops cleanly on the warning signal",
    f"RHF {BASIS}", blocks="%md\n  steps 2000000\n  dt 10\nend\n", wall=20, extra={"allow_rc": [1, 2, 130, 138, 143]})

# =========================================================================================== 20 benchmark matrices
add("bench_dry", "20 Benchmark matrices", "SbH curve, 5 Hamiltonians x 4 methods x 2 contractions (dry run)", body=(
    "%benchmark\n  dimer Sb,H\n  distances 1.4:3.4:0.25\n  hamiltonians nr,sfx2c1e,dkh2,x2c1e,dc\n"
    "  methods hf,mp2,ccsd(t),casscf\n  cas 6,6\n  basis x2c-SVPall\n  contraction both\n  multiplicity 3\n"
    "  workdir bench\n  dryrun true\nend\n"))
add("bench_run", "20 Benchmark matrices", "SbH curve: NR, sfX2C, X2C, DC x HF, MP2, CCSD(T) (5 points, run)", body=(
    "%benchmark\n  dimer Sb,H\n  distances 1.5,1.7,2.0,2.5,3.2\n  hamiltonians nr,sfx2c1e,x2c1e,dc\n"
    "  methods hf,mp2,ccsd(t)\n  basis x2c-SVPall\n  contraction contracted\n  frozencore auto\n  multiplicity 3\n"
    "  workdir bench\n  workers 1\nend\n"), wall=7200)

# =========================================================================================== 21 refusals
for k, route, rx in [("unknown_keyword", f"B3LPY {BASIS}", r"(?i)unknown keyword"),
                     ("bad_basis", "RHF cc-pVQQQ", r"(?i)(basis|not found|unknown)"),
                     ("ecp_4c", "DHF def2-SVP", r"(?i)ECP"),
                     ("ecp_pp", "GHF X2C cc-pVDZ-PP", r"(?i)ECP"),
                     ("cas_too_big", f"RHF CASSCF(40,40) {BASIS}", r"(?i)(active space|too many|too large|orbitals)"),
                     ("nmr_dhf", f"DHF {BASIS} NMR", r"(?i)(nonrelativistic|rhf/rks|NMR)"),
                     ("gtensor_closed", f"DHF {BASIS} GTensor", r"(?i)(Kramers doublet|odd number)"),
                     ("pauli_uhf", f"UHF {BASIS} Pauli", r"(?i)(pauli|rhf/rks)"),
                     ("magnetizability_x2c", f"GHF X2C {BASIS} Magnetizability", r"(?i)(nonrelativistic|rhf/rks)"),
                     ("nmr_sfx2c", f"RHF SFX2C {BASIS} NMR", r"(?i)nonrelativistic closed-shell")]:
    add(f"err_{k}", "21 Clear refusals", f"must be refused: {route}", route, geom="c" if k == "pauli_uhf" else "n",
        error=rx)
add("err_ssc_x2c", "21 Clear refusals", "must be refused: spin-spin couplings on GHF X2C", f"GHF X2C {BASIS}",
    blocks="%eprnmr\n  ssc all\nend\n", error=r"(?i)nonrelativistic")
add("err_read_first", "21 Clear refusals", "'* read' in the first step", body=f"! RHF {BASIS}\n* read\n",
    error=r"(?i)no previous step|first step")


# ------------------------------------------------------------------------------------------- write
def main():
    if CARDS.exists():
        shutil.rmtree(CARDS)
    CARDS.mkdir()
    for c in CASES:
        d = CARDS / c["id"]
        d.mkdir()
        for name, text in FILES[c["id"]].items():
            (d / name).write_text(text)
    man = {"set": "sbh3", "built": None, "catrina_build": None, "scheduler": "slurm", "cluster": "nibi",
           "account": "def-ayers", "cores": 8, "mem": "256G", "max_active": 15, "poll_minutes": 10,
           "molecule": "SbH3 (stibine), SbH3+ and SbH", "cases": CASES}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    cats = {}
    for c in CASES:
        cats[c["cat"]] = cats.get(c["cat"], 0) + 1
    for k in sorted(cats):
        print(f"  {k:<42s} {cats[k]:4d}")
    print(f"{len(CASES)} cases -> {CARDS}")


if __name__ == "__main__":
    main()
