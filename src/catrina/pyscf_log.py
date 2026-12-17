"""The information that PySCF prints for a (four-component) Hartree-Fock / Kohn-Sham run, in PySCF's own format.

CATRINA's four-component SCF is PySCF's Dirac-Hartree-Fock (staged, with the transverse Gaunt/Breit
interaction lagged), so its log carries what a PySCF user is used to reading: the system and version header,
the [INPUT] block with the geometry and the basis set, nuclear repulsion and the number of shells and
primitives, the SCF flags, the cycles (``cycle= n E= ... delta_E= ... |g|= ... |ddm|= ...``), the converged
energy, the SCF summary and the spinor energies (``MO #n energy= ... occ= ...``).

The header and the flags are produced by PySCF itself (``Mole.dump_input`` and ``SCF.dump_flags``), so they
are exactly what PySCF prints; the cycles are those that CATRINA's solver recorded.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np


def _capture(fn):
    buf = io.StringIO()
    fn(buf)
    return buf.getvalue()


def header(mol) -> str:
    """System, versions, [INPUT] block, basis set, nuclear repulsion and size of the basis (PySCF's own)."""
    old_out, old_v = mol.stdout, mol.verbose
    buf = io.StringIO()
    try:
        mol.stdout, mol.verbose = buf, 5
        mol.dump_input()
    finally:
        mol.stdout, mol.verbose = old_out, old_v
    txt = buf.getvalue()
    txt = "\n".join(l for l in txt.splitlines() if not l.startswith("WARN: input file does not exist"))
    # PySCF copies the source of the Python script that started it (here CATRINA's own launcher): leave it out
    txt = re.sub(r"#INFO: \*+ input file is .*?#INFO: \*+ input file end \*+\n?", "", txt, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", txt).strip("\n") + "\n"


def flags(mol, method="dhf", xc=None, conv=1e-9, max_cycle=50, interaction="coulomb", with_ssss=True,
          light_speed=None) -> str:
    """The flags block that PySCF prints at the start of the SCF (PySCF's own ``dump_flags``)."""
    from pyscf import scf
    from pyscf import lib
    old_out, old_v = mol.stdout, mol.verbose
    old_c = lib.param.LIGHT_SPEED
    buf = io.StringIO()
    try:
        if light_speed:
            lib.param.LIGHT_SPEED = float(light_speed)  # printed value = the speed of light of this run
        mol.stdout, mol.verbose = buf, 5
        if method == "dks":
            from pyscf import dft
            mf = dft.DKS(mol, xc=xc or "lda,vwn") if hasattr(dft, "DKS") else scf.DHF(mol)
        elif method in ("dhf",):
            mf = scf.DHF(mol)
        elif method in ("ghf",):
            mf = scf.GHF(mol)
        elif method in ("uhf",):
            mf = scf.UHF(mol)
        elif method in ("rks", "uks", "gks"):
            from pyscf import dft
            mf = {"rks": dft.RKS, "uks": dft.UKS, "gks": dft.GKS}[method](mol, xc=xc or "lda,vwn")
        else:
            mf = scf.RHF(mol)
        mf.stdout, mf.verbose = buf, 5
        mf.conv_tol, mf.max_cycle = conv, max_cycle
        if hasattr(mf, "with_gaunt"):
            mf.with_ssss = with_ssss
            mf.with_gaunt = interaction in ("gaunt", "breit")
            mf.with_breit = interaction == "breit"
        mf.dump_flags()
    finally:
        mol.stdout, mol.verbose = old_out, old_v
        lib.param.LIGHT_SPEED = old_c
    txt = buf.getvalue()
    txt = re.sub(r"chkfile to save SCF result = \S+", "chkfile to save SCF result = (not used by CATRINA)", txt)
    return txt.strip("\n") + "\n"


def _g(x, n):
    return f"{x:.{n}g}"


def cycle_line(n, e, de, g, ddm=None):
    s = f"cycle= {n} E= {e:.15g}  delta_E= {de:4.3g}  |g|= {g:4.3g}"
    if ddm is not None and np.isfinite(ddm):
        s += f"  |ddm|= {ddm:4.3g}"
    return s


def cycles(stages) -> str:
    """stages: [(label, [dict(cycle, E, dE, g, ddm)], note)] -> PySCF-style cycle lines."""
    out = []
    for label, rows, notes in stages:
        out.append(f"--- {label}")
        for r in rows:
            out.append(cycle_line(r["cycle"], r["E"], r.get("dE", 0.0), r.get("g", float("nan")), r.get("ddm")))
        for n in notes or []:
            out.append("    " + n)
        out.append("")
    return "\n".join(out)


def summary(e_tot, converged=True, terms=None, gap_ev=None, extra=None) -> str:
    """'converged SCF energy' line and the SCF summary block, as PySCF prints them."""
    L = []
    L.append(f"converged SCF energy = {e_tot:.15g}" if converged
             else f"SCF not converged.\nSCF energy = {e_tot:.15g}")
    L.append("")
    L.append("**** SCF Summaries ****")
    L.append(f"{'Total Energy =':<40s}{e_tot:>18.12f}")
    t = terms or {}
    for key, lab in (("nuclear_repulsion", "Nuclear Repulsion Energy ="), ("one_electron", "One-electron Energy ="),
                     ("two_electron", "Two-electron Energy ="), ("coulomb", "Two-electron Coulomb Energy ="),
                     ("exchange", "Two-electron Exchange Energy ="), ("xc", "DFT Exchange-Correlation Energy ="),
                     ("gaunt", "Gaunt Energy ="), ("breit", "Breit Energy =")):
        if t.get(key) is not None:
            L.append(f"{lab:<40s}{float(t[key]):>18.12f}")
    if gap_ev is not None:
        L.append(f"{'HOMO-LUMO gap [eV] =':<40s}{gap_ev:>18.12f}")
    for k, v in (extra or {}).items():
        L.append(f"{k:<40s}{v}")
    return "\n".join(L) + "\n"


def mo_energies(e, occ=None, n_neg=0) -> str:
    """'**** MO energy ****' as PySCF prints it (four-component: negative-energy solutions first)."""
    e = np.asarray(e, float)
    L = ["**** MO energy ****"]
    if n_neg:
        L.append(f"(the first {n_neg} solutions are the negative-energy (positron) branch; the electrons "
                 f"occupy the positive-energy branch that starts at MO #{n_neg + 1})")
    for i, x in enumerate(e):
        o = "" if occ is None else f" occ= {float(occ[i]):g}"
        L.append(f"MO #{i + 1:<4d} energy= {x:<19.15g}{o}")
    return "\n".join(L) + "\n"


def dhf_files(calc_dir):
    """Converged DHF spinor energies and occupations saved by the engine (<stem>_calc/SCF/*/dhf_mo_*.npy)."""
    calc = Path(calc_dir)
    if not calc.is_dir():
        return None
    for sub in sorted((calc / "SCF").glob("*")):
        pe, po = sub / "dhf_mo_energy.npy", sub / "dhf_mo_occ.npy"
        if pe.is_file():
            try:
                e = np.load(pe)
                occ = np.load(po) if po.is_file() else None
                import json
                man = {}
                if (sub / "manifest.json").is_file():
                    man = json.loads((sub / "manifest.json").read_text())
                return {"energy": e, "occ": occ, "manifest": man, "dir": sub}
            except Exception:
                return None
    return None
