"""Complete-basis-set (CBS) extrapolation of SCF and correlation energies over a series of correlation-consistent
basis sets, at any level and Hamiltonian of catrina-scf.

Correlation energy (the X^-3 law of the partial-wave expansion; Helgaker, Klopper, Koch & Noga, J. Chem. Phys.
106, 9639 (1997); Halkier, Helgaker, Joergensen, Klopper, Koch, Olsen & Wilson, Chem. Phys. Lett. 286, 243
(1998)):
    E_corr(CBS) = (X^3 E_X - Y^3 E_Y) / (X^3 - Y^3)                       scheme 'helgaker'
    E_corr(CBS) = (X^b E_X - Y^b E_Y) / (X^b - Y^b),   b = beta             scheme 'power' (e.g. Truhlar's 2.2,
                                                                           Chem. Phys. Lett. 294, 45 (1998))
SCF energy:
    E_X = E_CBS + A (X + 1) exp(-9 sqrt(X))                                 'karton-martin' (two points;
                                                                           Theor. Chem. Acc. 115, 330 (2006))
    E_X = E_CBS + B exp(-C X)                                               'feller' (three points;
                                                                           J. Chem. Phys. 96, 6104 (1992))
    E_X = E_CBS + A X^-alpha                                                'power' (alpha = 3.4 for Truhlar's
                                                                           cc-pVDZ/TZ pair)
The evidence is the helium atom: with full CI in cc-pV5Z and cc-pV6Z the X^-3 extrapolation recovers the exact
correlation energy (-0.0420444 Eh, from the exact nonrelativistic energy -2.903724377 Eh of Pekeris/Drake and
the Hartree-Fock limit -2.861679996 Eh) to 0.03 mEh, nine times better than the largest basis
(tests/unit/test_cbs_counterpoise.py).

    catrina-cbs mol.xyz --family "cc-pV{X}Z" --cardinals 3,4 -- --method rhf --correlation "ccsd(t)"
    catrina-cbs mol.xyz --family "aug-cc-pV{X}Z" --cardinals 2,3,4 --scf-scheme feller -- --method rhf --correlation mp2
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


def corr_two_point(eX, X, eY, Y, beta=3.0):
    """Two-point inverse-power extrapolation of a correlation energy."""
    return (X ** beta * eX - Y ** beta * eY) / (X ** beta - Y ** beta)


def scf_karton_martin(eX, X, eY, Y):
    """E_X = E_CBS + A (X+1) exp(-9 sqrt X), from two cardinal numbers."""
    fX, fY = (X + 1) * math.exp(-9 * math.sqrt(X)), (Y + 1) * math.exp(-9 * math.sqrt(Y))
    A = (eX - eY) / (fX - fY)
    return eX - A * fX


def scf_feller(e1, e2, e3):
    """E_X = E_CBS + B exp(-C X) from three consecutive cardinal numbers (X, X+1, X+2)."""
    d1, d2 = e1 - e2, e2 - e3
    if d1 == d2 or d1 * d2 <= 0:
        raise ValueError("Feller extrapolation needs monotonic, decelerating energies")
    return e3 - d2 * d2 / (d1 - d2)


def scf_power(eX, X, eY, Y, alpha=3.4):
    return corr_two_point(eX, X, eY, Y, alpha)


def extrapolate(points, scf_scheme="karton-martin", corr_scheme="helgaker", beta=3.0, alpha=3.4):
    """points: {X: (E_scf, E_corr)}; returns a dict with the CBS energies and what was used."""
    Xs = sorted(points)
    if len(Xs) < 2:
        raise ValueError("at least two basis sets")
    X, Y = Xs[-1], Xs[-2]
    out = {"cardinals": Xs, "scf_scheme": scf_scheme, "corr_scheme": corr_scheme}
    es = {x: points[x][0] for x in Xs}
    if scf_scheme == "feller":
        if len(Xs) < 3:
            raise ValueError("feller needs three basis sets")
        out["scf_cbs"] = scf_feller(es[Xs[-3]], es[Xs[-2]], es[Xs[-1]])
    elif scf_scheme == "karton-martin":
        out["scf_cbs"] = scf_karton_martin(es[X], X, es[Y], Y)
    elif scf_scheme == "power":
        out["scf_cbs"] = scf_power(es[X], X, es[Y], Y, alpha)
    else:                                                   # 'none': the largest basis
        out["scf_cbs"] = es[X]
    if points[X][1] is not None:
        b = 3.0 if corr_scheme == "helgaker" else beta
        out["corr_cbs"] = corr_two_point(points[X][1], X, points[Y][1], Y, b)
        out["beta"] = b
        out["total_cbs"] = out["scf_cbs"] + out["corr_cbs"]
    else:
        out["total_cbs"] = out["scf_cbs"]
    out["largest_basis_total"] = points[X][0] + (points[X][1] or 0.0)
    out["extrapolation_increment"] = out["total_cbs"] - out["largest_basis_total"]
    return out


def run_series(structure, family, cardinals, scf_argv, workdir, log=print):
    """Runs catrina-scf with every basis of the series; returns {X: (E_scf, E_corr)} and the files."""
    letters = {2: "D", 3: "T", 4: "Q", 5: "5", 6: "6", 7: "7"}
    method = None
    if "--correlation" in scf_argv:
        method = scf_argv[scf_argv.index("--correlation") + 1].split(",")[0]
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    points, files = {}, {}
    for X in cardinals:
        basis = family.replace("{X}", letters[X])
        out = workdir / f"X{X}"
        out.mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", "catrina.scf_cli", str(Path(structure).resolve()), "--basis", basis,
               "--outdir", str(out)] + list(scf_argv)
        log(f"catrina-cbs: {basis} ...")
        r = subprocess.run(cmd, capture_output=True, text=True)
        js = sorted(out.glob("*_scf.json"))
        if r.returncode != 0 or not js:
            raise SystemExit(f"catrina-scf failed for {basis}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        res = json.loads(js[0].read_text())
        e_scf = float(res.get("e_tot"))
        e_corr = None
        if method:
            cm = res.get("correlation_methods") or {}
            c = cm.get(method) or res.get("correlation") or {}
            e_corr = float(c["e_corr"])
            e_scf = float(c.get("e_reference", e_scf))
        points[X] = (e_scf, e_corr)
        files[X] = str(js[0])
        log(f"            E(SCF) = {e_scf:.10f}" + (f"   E(corr, {method}) = {e_corr:.10f}" if method else ""))
    return points, files


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    scf_argv = []
    if "--" in argv:
        i = argv.index("--")
        argv, scf_argv = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="catrina-cbs", description=__doc__.split("\n\n")[0])
    ap.add_argument("structure")
    ap.add_argument("--family", default="cc-pV{X}Z", help="basis family with {X} for the cardinal letter")
    ap.add_argument("--cardinals", default="3,4", help="cardinal numbers, e.g. 3,4 or 2,3,4")
    ap.add_argument("--scf-scheme", default="karton-martin", choices=("karton-martin", "feller", "power", "none"))
    ap.add_argument("--corr-scheme", default="helgaker", choices=("helgaker", "power"))
    ap.add_argument("--beta", type=float, default=3.0, help="exponent of --corr-scheme power")
    ap.add_argument("--alpha", type=float, default=3.4, help="exponent of --scf-scheme power")
    ap.add_argument("--energies", default="", help="skip the calculations: 'X:Escf:Ecorr,...' (Eh)")
    ap.add_argument("--workdir", default="cbs_work")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.energies:
        points = {}
        for item in a.energies.split(","):
            p = item.split(":")
            points[int(p[0])] = (float(p[1]), float(p[2]) if len(p) > 2 and p[2] else None)
        files = {}
    else:
        points, files = run_series(a.structure, a.family, [int(x) for x in a.cardinals.split(",")], scf_argv,
                                   a.workdir)
    res = extrapolate(points, a.scf_scheme, a.corr_scheme, a.beta, a.alpha)
    res["points"] = {str(k): v for k, v in points.items()}
    res["files"] = {str(k): v for k, v in files.items()}
    res["family"] = a.family
    from catrina import log_beauty
    print(log_beauty.cbs_report(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
