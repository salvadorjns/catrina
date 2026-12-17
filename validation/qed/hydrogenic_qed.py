#!/usr/bin/env python3
"""First-order QED shifts of hydrogen-like ions with CATRINA's effective QED potentials, compared with the
exact one-loop values of Yerokhin & Shabaev, J. Phys. Chem. Ref. Data 44, 033103 (2015) (arXiv:1506.01885),
Table II: point-nucleus SE(pnt), Ue(pnt), WK(pnt) plus the finite-size corrections (fns), in units of F(Z alpha):
    Delta E = (alpha/pi) (Z alpha)^4 / n^3  F  m c^2.
CATRINA: four-component one-electron Dirac matrix (RKB, Gaussian nucleus), even-tempered s/p basis, shifts as
expectation values over the unperturbed spinors.  usage: hydrogenic_qed.py [Z ...]"""
import json
import math
import sys

import numpy as np
from pyscf import gto, lib

# Yerokhin & Shabaev 2015: (pnt + fns) for 1s, 2s, 2p1/2, 2p3/2
REF = {
    60: {"SE": [1.683836 - 0.001831, 2.094518 - 0.002184, 0.054763 - 0.000046, 0.221641 - 0.000015],
         "Ue": [-0.267463 + 0.001411, -0.307130 + 0.001673, -0.018773 + 0.000057, -0.001876 - 0.000001],
         "WK1s": 0.007523 - 0.000182},
    70: {"SE": [1.567407 - 0.003729, 2.042891 - 0.004791, 0.112733 - 0.000170, 0.244093 - 0.000047],
         "Ue": [-0.292650 + 0.003100, -0.354174 + 0.003931, -0.031087 + 0.000198, -0.002490 - 0.000001],
         "WK1s": 0.010614 - 0.000368},
    80: {"SE": [1.502777 - 0.007294, 2.063906 - 0.01020, 0.188226 - 0.000555, 0.267186 - 0.000118],
         "Ue": [-0.331025 + 0.006585, -0.426680 + 0.009046, -0.051786 + 0.000645, -0.003199 - 0.000001],
         "WK1s": 0.014838 - 0.000715},
    90: {"SE": [1.487542 - 0.01571, 2.166883 - 0.02420, 0.293072 - 0.001920, 0.290668 - 0.000285],
         "Ue": [-0.390672 + 0.01535, -0.542896 + 0.02314, -0.088728 + 0.002297, -0.004019 - 0.000002],
         "WK1s": 0.020906 - 0.001514},
    100: {"SE": [1.53020 - 0.03406, 2.38312 - 0.0584, 0.45171 - 0.00670, 0.31413 - 0.00060],
          "Ue": [-0.48903 + 0.03643, -0.74353 + 0.0612, -0.16084 + 0.00843, -0.00497],
          "WK1s": 0.03027 - 0.00326},
    110: {"SE": [1.66006 - 0.0830, 2.79359 - 0.1601, 0.72310 - 0.02704, 0.33678 - 0.00118],
          "Ue": [-0.67061 + 0.0989, -1.13691 + 0.1875, -0.32311 + 0.03649, -0.00608],
          "WK1s": 0.04643 - 0.00803},
}
LABELS = ["1s", "2s", "2p1/2", "2p3/2"]
NS = [1, 2, 2, 2]


def ion(z, nmax=2):
    from pyscf.data import elements
    sym = elements.ELEMENTS[z]
    lo = 0.02 * z * z / 100 / (nmax / 2) ** 2
    es = np.geomspace(lo, 5e9, 44 + 6 * (nmax - 2))
    ep = np.geomspace(lo, 5e7, 32 + 6 * (nmax - 2))
    bas = [[0, [float(e), 1.0]] for e in es] + [[1, [float(e), 1.0]] for e in ep]
    return gto.M(atom=f"{sym} 0 0 0", basis={sym: bas}, charge=z - 1, spin=1, verbose=0, nucmod={sym: "G"})


def states(mol, h, S, n2c, nmax=2):
    """Bound states by symmetry: {'s': [1s, 2s, ...], 'p1/2': [2p1/2, ...], 'p3/2': [...]}, one of each Kramers set."""
    from scipy.linalg import eigh
    e, C = eigh(h, S)
    pos = np.where(e > -lib.param.LIGHT_SPEED ** 2)[0][:8 * nmax * nmax]
    lab = mol.spinor_labels()
    kinds = {"s": np.array(["s1/2" in l for l in lab]), "p1/2": np.array(["p1/2" in l for l in lab]),
             "p3/2": np.array(["p3/2" in l for l in lab])}
    out = {"s": [], "p1/2": [], "p3/2": []}
    for k in pos:
        cl = C[:n2c, k]
        w = {kk: float(np.sum(np.abs(cl[m]) ** 2)) for kk, m in kinds.items()}
        kind = max(w, key=w.get)
        if out[kind] and abs(e[k] - out[kind][-1][0]) < 1e-7 * abs(e[k]):
            continue                                           # Kramers / m_j partner
        out[kind].append((e[k], C[:, k]))
    return out


def shifts(z, which, n=2, r_rms_fm=None):
    from catrina.nuclear_qed import NuclearModel
    from catrina.scf_dirac import DiracSCF
    mol = ion(z, n)
    rr = {mol.atom_pure_symbol(0): r_rms_fm} if r_rms_fm else None
    base = NuclearModel(mol, fermi=False, r_rms_fm=rr)
    kw = {"uehling": {"uehling": True}, "se": {"self_energy": "fg"}, "se_el": {"self_energy": "fg", "magnetic": False},
          "wk": {"wichmann_kroll": True}, "pz": {"self_energy": "pz"}}[which]
    model = NuclearModel(mol, fermi=False, r_rms_fm=rr, **kw)
    h0, S, n2c = DiracSCF(mol, nuclear_model=base).matrices()
    h1, _, _ = DiracSCF(mol, nuclear_model=model).matrices()
    st = states(mol, h0, S, n2c, n)
    c = lib.param.LIGHT_SPEED
    alpha = 1 / c
    def F(e_v, nn):
        e, v = e_v
        d = float(np.real(v.conj() @ (h1 - h0) @ v) / np.real(v.conj() @ S @ v))
        return d / ((alpha / math.pi) * (z * alpha) ** 4 * c * c / nn ** 3)
    if n == 2:
        f = [F(st["s"][0], 1), F(st["s"][1], 2), F(st["p1/2"][0], 2), F(st["p3/2"][0], 2)]
    else:                                                 # ns, np1/2, np3/2 for this n
        f = [F(st["s"][n - 1], n), F(st["p1/2"][n - 2], n), F(st["p3/2"][n - 2], n)]
    return f, model.report[0]


# Ginges & Berengut, J. Phys. B 49, 095001 (2016), Table I: FG radiative potential (point nucleus) for n = 5
GB_FGRP_N5 = {55: (2.2027, 0.0891, 0.2540), 87: (2.0939, 0.3429, 0.3438), 119: (3.0499, 1.1687, 0.4750)}
GB_EXACT_N5 = {55: (2.2012, 0.0867, 0.2475), 87: (2.0965, 0.3465, 0.3469), 119: (3.0642, 1.257, 0.4686)}


if __name__ == "__main__" and sys.argv[1:2] == ["n5"]:
    for z in [int(a) for a in sys.argv[2:]] or [55, 87]:
        f, _ = shifts(z, "se", n=5, r_rms_fm=0.05)
        print(f"Z = {z}  n = 5  FG self-energy (point-like nucleus): 5s {f[0]:+.4f} 5p1/2 {f[1]:+.4f} 5p3/2 {f[2]:+.4f}")
        print(f"          Ginges-Berengut FGRP:               5s {GB_FGRP_N5[z][0]:+.4f} 5p1/2 {GB_FGRP_N5[z][1]:+.4f} "
              f"5p3/2 {GB_FGRP_N5[z][2]:+.4f}   exact: {GB_EXACT_N5[z]}")
    sys.exit(0)

if __name__ == "__main__":
    zs = [int(a) for a in sys.argv[1:]] or [60, 80, 90, 110]
    out = {}
    for z in zs:
        row = {}
        for which in ("uehling", "se", "se_el", "wk"):
            f, rep = shifts(z, which)
            row[which] = f
        ref = REF.get(z)
        out[z] = row
        print(f"Z = {z}")
        for i, lab in enumerate(LABELS):
            line = f"  {lab:6s} Ue {row['uehling'][i]:+.5f}"
            if ref:
                line += f" (ref {ref['Ue'][i]:+.5f})"
            line += f"   SE(FG) {row['se'][i]:+.5f} [electric only {row['se_el'][i]:+.5f}]"
            if ref:
                line += f" (ref {ref['SE'][i]:+.5f}, {100 * (row['se'][i] / ref['SE'][i] - 1):+.1f}%)"
            if i == 0:
                line += f"   WK {row['wk'][0]:+.5f}" + (f" (ref {ref['WK1s']:+.5f})" if ref else "")
            print(line)
    json.dump(out, open("hydrogenic_qed_results.json", "w"), indent=1)
