"""Interaction energies with the Boys-Bernardi counterpoise correction of the basis-set superposition error
(Boys & Bernardi, Mol. Phys. 19, 553 (1970); van Duijneveldt, van Duijneveldt-van de Rijdt & van Lenthe, Chem.
Rev. 94, 1873 (1994)).

For a complex AB of fragments A and B at the geometry of the complex, with E_X(Y) the energy of X in the basis of
Y (the atoms of Y that are not in X are ghost atoms: basis functions without nucleus or electrons),

    Delta E (uncorrected) = E_AB(AB) - E_A(A) - E_B(B)
    Delta E (CP)          = E_AB(AB) - E_A(AB) - E_B(AB)
    BSSE                  = [E_A(A) - E_A(AB)] + [E_B(B) - E_B(AB)]    (>= 0 for variational methods)

Levels: rhf, uhf, rks, uks with the nr or sfx2c1e Hamiltonian, plus MP2, CCSD or CCSD(T) on the HF reference
(PySCF). The fragments are given as atom ranges (1-based) with their charges and multiplicities.

    catrina-cp dimer.xyz --fragments 1-3,4-6 --method rhf --basis aug-cc-pvdz --correlation "ccsd(t)"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EH_KCAL = 627.509474
EH_KJ = 2625.499639


def parse_fragments(text, natm):
    frags = []
    for part in text.split(","):
        idx = []
        for r in part.split("+"):
            if "-" in r:
                a, b = r.split("-")
                idx += list(range(int(a) - 1, int(b)))
            else:
                idx.append(int(r) - 1)
        frags.append(sorted(idx))
    allidx = sorted(i for f in frags for i in f)
    if allidx != list(range(natm)) or len(frags) != 2:
        raise SystemExit("--fragments must split all atoms into two fragments, e.g. 1-3,4-6")
    return frags


def core_orbitals(symbols, present):
    """Noble-gas cores of the real (non-ghost) atoms: the frozen core of the correlation treatment."""
    from pyscf.data import elements
    n = 0
    for i, s in enumerate(symbols):
        if i not in present:
            continue
        z = elements.charge(s)
        n += 0 if z <= 2 else 1 if z <= 10 else 5 if z <= 18 else 9 if z <= 36 else 18 if z <= 54 else \
            27 if z <= 86 else 43
    return n


def energy(symbols, coords_A, present, basis, method="rhf", xc="pbe0", hamiltonian="nr", charge=0, spin=0,
           correlation=None, conv=1e-10, frozen_core=True):
    """Energy of the atoms in `present` in the basis of all atoms (the others are ghosts). The correlation
    treatment freezes the noble-gas cores of the real atoms (frozen_core=True): correlating cores in bases without
    core functions gives a large, spurious core BSSE."""
    from pyscf import cc, dft, gto, mp, scf
    atoms = [((s if i in present else f"ghost-{s}"), tuple(x)) for i, (s, x) in enumerate(zip(symbols, coords_A))]
    mol = gto.M(atom=atoms, basis=basis, charge=charge, spin=spin, verbose=0, unit="Angstrom")
    if method in ("rks", "uks"):
        mf = (dft.RKS if method == "rks" else dft.UKS)(mol)
        mf.xc = xc
    else:
        mf = (scf.RHF if method == "rhf" else scf.UHF)(mol)
    if hamiltonian == "sfx2c1e":
        mf = mf.x2c()
    mf.conv_tol = conv
    mf.max_cycle = 300
    e = mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        e = mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    out = {"scf": float(e)}
    if correlation:
        c = correlation.lower()
        nfc = core_orbitals(symbols, present) if frozen_core else 0
        fz = nfc or None
        out["frozen_core"] = nfc
        if c == "mp2":
            out["corr"] = float(mp.MP2(mf, frozen=fz).kernel()[0])
        elif c in ("ccsd", "ccsd(t)"):
            m = cc.CCSD(mf, frozen=fz)
            m.conv_tol = 1e-9
            m.kernel()
            ec = float(m.e_corr)
            if c == "ccsd(t)":
                ec += float(m.ccsd_t())
            out["corr"] = ec
        else:
            raise SystemExit("--correlation: mp2, ccsd or ccsd(t)")
        out["total"] = out["scf"] + out["corr"]
    else:
        out["total"] = out["scf"]
    return out


def counterpoise(symbols, coords_A, frags, basis, method="rhf", xc="pbe0", hamiltonian="nr", charges=(0, 0, 0),
                 spins=(0, 0, 0), correlation=None, log=print, frozen_core=True):
    allat = set(range(len(symbols)))
    A, B = set(frags[0]), set(frags[1])

    def sub(idx):
        return [symbols[i] for i in sorted(idx)], [coords_A[i] for i in sorted(idx)]
    kw = dict(basis=basis, method=method, xc=xc, hamiltonian=hamiltonian, correlation=correlation,
              frozen_core=frozen_core)
    log("counterpoise: E_AB(AB)")
    eAB = energy(symbols, coords_A, allat, charge=charges[0], spin=spins[0], **kw)
    log("counterpoise: E_A(AB), E_B(AB) (ghost partners)")
    eA_AB = energy(symbols, coords_A, A, charge=charges[1], spin=spins[1], **kw)
    eB_AB = energy(symbols, coords_A, B, charge=charges[2], spin=spins[2], **kw)
    log("counterpoise: E_A(A), E_B(B) (own basis)")
    sA, xA = sub(A)
    sB, xB = sub(B)
    eA = energy(sA, xA, set(range(len(sA))), charge=charges[1], spin=spins[1], **kw)
    eB = energy(sB, xB, set(range(len(sB))), charge=charges[2], spin=spins[2], **kw)
    res = {"levels": [k for k in ("scf", "total") if k in eAB], "frozen_core": eAB.get("frozen_core", 0)}
    for k in res["levels"]:
        unc = eAB[k] - eA[k] - eB[k]
        cp = eAB[k] - eA_AB[k] - eB_AB[k]
        bsse = (eA[k] - eA_AB[k]) + (eB[k] - eB_AB[k])
        res[k] = {"E_AB_AB": eAB[k], "E_A_AB": eA_AB[k], "E_B_AB": eB_AB[k], "E_A_A": eA[k], "E_B_B": eB[k],
                  "dE_uncorrected": unc, "dE_cp": cp, "bsse": bsse,
                  "dE_uncorrected_kcal": unc * EH_KCAL, "dE_cp_kcal": cp * EH_KCAL, "bsse_kcal": bsse * EH_KCAL}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-cp", description=__doc__.split("\n\n")[0])
    ap.add_argument("structure", help="xyz file of the complex")
    ap.add_argument("--fragments", required=True, help="two atom ranges, 1-based: e.g. 1-3,4-6")
    ap.add_argument("--method", default="rhf", choices=("rhf", "uhf", "rks", "uks"))
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--hamiltonian", default="nr", choices=("nr", "sfx2c1e"))
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--correlation", default=None, help="mp2, ccsd or ccsd(t)")
    ap.add_argument("--charges", default="0,0,0", help="complex,A,B")
    ap.add_argument("--multiplicities", default="1,1,1", help="complex,A,B")
    ap.add_argument("--all-electron", action="store_true", help="correlate the cores too (default: frozen core)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    L = Path(a.structure).read_text().split("\n")
    n = int(L[0])
    syms = [L[2 + i].split()[0] for i in range(n)]
    X = [[float(v) for v in L[2 + i].split()[1:4]] for i in range(n)]
    frags = parse_fragments(a.fragments, n)
    ch = [int(v) for v in a.charges.split(",")]
    sp = [int(v) - 1 for v in a.multiplicities.split(",")]
    res = counterpoise(syms, X, frags, a.basis, a.method, a.xc, a.hamiltonian, ch, sp, a.correlation,
                       frozen_core=not a.all_electron)
    res.update(structure=a.structure, fragments=a.fragments, method=a.method, basis=a.basis,
               hamiltonian=a.hamiltonian, correlation=a.correlation)
    from catrina import log_beauty
    print(log_beauty.cp_report(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
