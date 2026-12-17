"""Finite-nucleus models for every element up to Z = 118.

Gaussian nuclear charge distribution (Visscher & Dyall)
-------------------------------------------------------
rho(r) = Z (zeta/pi)^(3/2) exp(-zeta r^2),  zeta = 3 / (2 <r^2>),
with the root-mean-square radius from the empirical formula used by Visscher and Dyall
(At. Data Nucl. Data Tables 67, 207 (1997), Eq. 11):

    r_rms / fm = 0.836 A^(1/3) + 0.570,

A = nuclear mass number.  This is the model of PySCF's ``nucmod='G'`` (``gto.mole.dyall_nuc_mod``),
of DIRAC and of ORCA's ``FiniteNuc``.

Why this module exists
----------------------
PySCF takes A from ``pyscf.data.elements.ISOTOPE_MAIN``, which is 0 for Z = 110-118 (Ds ... Og):
the formula then gives r_rms = 0.570 fm instead of about 6 fm, i.e. a nucleus ten times too small,
which changes the s1/2 and p1/2 spinors and the total energy of superheavy-element molecules
substantially.  CATRINA therefore always passes an explicit mass number for every atom, records
it in the provenance, and refuses an element without one.

Mass numbers: ``ISOTOPE_MAIN`` where defined (Z <= 109); for Z = 110-118 the mass number of the
longest-lived known isotope, i.e. the rounded value of ``pyscf.data.elements.MASSES`` (IUPAC
convention for elements without stable isotopes): Ds 281, Rg 282, Cn 285, Nh 286, Fl 289, Mc 290,
Lv 293, Ts 294, Og 294.  A user can override any of them (``--nuclear-mass-numbers Og=294``).
"""
from __future__ import annotations

import math

BOHR_IN_FM = 52917.7210903          # 1 bohr in fm (CODATA 2018); PySCF uses 52917.7249 (older value)
PYSCF_BOHR_IN_FM = 52917.7249       # the constant inside pyscf.gto.mole.dyall_nuc_mod

# longest-lived known isotopes for the elements PySCF leaves at 0
SUPERHEAVY_MASS_NUMBERS = {110: 281, 111: 282, 112: 285, 113: 286, 114: 289, 115: 290, 116: 293, 117: 294, 118: 294}


def mass_number(z: int, overrides: dict | None = None, symbol: str | None = None) -> int:
    """Mass number A used for the finite-nucleus model of element Z."""
    from pyscf.data import elements
    z = int(z)
    if overrides:
        for key in (symbol, str(z)):
            if key is not None and key in overrides:
                return int(overrides[key])
    if z > 118:
        from catrina.superheavy import mass_number as _sh_a, ZMAX
        if z > ZMAX:
            raise ValueError(f"Z = {z} > {ZMAX}: beyond the supercritical charge no bound 1s1/2 state exists")
        return _sh_a(z)
    a = int(elements.ISOTOPE_MAIN[z]) if z < len(elements.ISOTOPE_MAIN) else 0
    if a <= 0:
        a = SUPERHEAVY_MASS_NUMBERS.get(z, 0)
    if a <= 0:
        raise ValueError(f"no nuclear mass number known for Z = {z}; give one with --nuclear-mass-numbers")
    return a


def rms_radius_fm(a: int) -> float:
    """Visscher-Dyall r_rms (fm) for mass number A."""
    return 0.836 * float(a) ** (1.0 / 3.0) + 0.570


def gaussian_zeta(a: int, bohr_in_fm: float = PYSCF_BOHR_IN_FM) -> float:
    """Exponent zeta (bohr^-2) of the Gaussian nucleus, zeta = 3/(2 r_rms^2).

    The default bohr/fm constant is PySCF's, so that the value equals the one PySCF itself uses for
    every element where its isotope table is complete (tested); use BOHR_IN_FM for CODATA 2018."""
    r = rms_radius_fm(a) / bohr_in_fm
    return 1.5 / (r * r)


def nucprop_for(symbols, overrides: dict | None = None) -> dict:
    """PySCF ``nucprop`` dict {label: {'mass': A}} for the given atom labels (e.g. 'Og', 'H^2')."""
    from pyscf.data import elements
    out = {}
    for lab in symbols:
        sym = str(lab).split("^")[0]
        z = elements.charge(sym)
        out[lab] = {"mass": mass_number(z, overrides, sym)}
    return out


def apply_to_mole(mol, overrides: dict | None = None) -> list:
    """Give a PySCF Mole with a Gaussian nuclear model explicit mass numbers for every atom label,
    rebuild it and return the per-atom provenance (Z, A, r_rms, zeta).  Atoms with a point nucleus
    are left unchanged."""
    from pyscf import gto
    labels = sorted({mol.atom_symbol(i) for i in range(mol.natm)})
    mol.nucprop = nucprop_for(labels, overrides)
    mol.build(dump_input=False, parse_arg=False)
    rows = []
    for i in range(mol.natm):
        z = int(mol.atom_charge(i))
        nm = int(mol._atm[i, gto.NUC_MOD_OF])
        a = int(mol.nucprop[mol.atom_symbol(i)]["mass"])
        zeta = float(mol._env[mol._atm[i, gto.PTR_ZETA]]) if nm != gto.NUC_POINT else None
        rows.append({"atom": i, "label": mol.atom_symbol(i), "Z": z, "mass_number": a,
                     "model": "point" if nm == gto.NUC_POINT else "gaussian",
                     "r_rms_fm": rms_radius_fm(a) if nm != gto.NUC_POINT else 0.0, "zeta_bohr-2": zeta,
                     "reference": "Visscher & Dyall, At. Data Nucl. Data Tables 67, 207 (1997)"})
        if zeta is not None and not math.isclose(zeta, gaussian_zeta(a), rel_tol=1e-12):
            raise RuntimeError(f"nuclear model of atom {i} ({mol.atom_symbol(i)}): zeta {zeta} != {gaussian_zeta(a)}")
    return rows
