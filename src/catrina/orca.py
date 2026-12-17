"""Preparing ORCA calculations: input files from XYZ coordinates, and the ORCA executables.

CATRINA needs an ORCA ``.gbw`` (geometry, basis set, orbitals) with an all-electron basis
set: the four-component calculation cannot use effective core potentials.  ORCA takes one
keyword per category on its ``!`` line, so the interface offers one choice for the
Hamiltonian, one for the method and one for the basis set.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# keyword -> description
RELATIVISTIC = {
    "X2C": "X2C, exact two-component (recommended by ORCA)",
    "DKH": "DKH2, second-order Douglas-Kroll-Hess",
    "ZORA": "ZORA, zeroth-order regular approximation",
    "": "None (non-relativistic; light elements only)",
}
# method keyword -> description (AUTOCI keywords for CID, CISD and CCD)
METHODS = {
    "HF": "Hartree-Fock (no correlation)",
    "MP2": "MP2",
    "AUTOCI-CID": "CID",
    "AUTOCI-CISD": "CISD",
    "AUTOCI-CCD": "CCD",
    "CCSD": "CCSD",
    "CCSD(T)": "CCSD(T)",
}
# basis -> (description, suitable Hamiltonians); all-electron sets only
BASIS_SETS = {
    # Karlsruhe x2c family (Pollak & Weigend 2017), H-Rn, for X2C
    "x2c-SVPall": ("Karlsruhe x2c-SVPall: double zeta + polarization, H–Rn (X2C)", ("X2C",)),
    "x2c-TZVPall": ("Karlsruhe x2c-TZVPall: triple zeta + polarization, H–Rn (X2C)", ("X2C",)),
    "x2c-TZVPPall": ("Karlsruhe x2c-TZVPPall: triple zeta + double polarization, H–Rn (X2C)", ("X2C",)),
    "x2c-QZVPall": ("Karlsruhe x2c-QZVPall: quadruple zeta + polarization, H–Rn (X2C)", ("X2C",)),
    "x2c-QZVPPall": ("Karlsruhe x2c-QZVPPall: quadruple zeta + double polarization, H–Rn (X2C)", ("X2C",)),
    # def2 recontracted for DKH2 or ZORA (Pantazis, Neese et al.), H-Kr
    "DKH-def2-SVP": ("def2-SVP recontracted for DKH2, H–Kr (heavier: SARC-DKH)", ("DKH",)),
    "DKH-def2-TZVP": ("def2-TZVP recontracted for DKH2, H–Kr", ("DKH",)),
    "DKH-def2-TZVPP": ("def2-TZVPP recontracted for DKH2, H–Kr", ("DKH",)),
    "DKH-def2-QZVPP": ("def2-QZVPP recontracted for DKH2, H–Kr", ("DKH",)),
    "SARC-DKH-TZVP": ("SARC-DKH-TZVP all-electron for Rb–Rn and Ac–Lr (DKH2)", ("DKH",)),
    "SARC-DKH-TZVPP": ("SARC-DKH-TZVPP all-electron for Rb–Rn and Ac–Lr (DKH2)", ("DKH",)),
    "SARC2-DKH-QZVP": ("SARC2-DKH-QZVP, quadruple zeta for the lanthanides La–Lu (DKH2)", ("DKH",)),
    "ZORA-def2-SVP": ("def2-SVP recontracted for ZORA, H–Kr", ("ZORA",)),
    "ZORA-def2-TZVP": ("def2-TZVP recontracted for ZORA, H–Kr", ("ZORA",)),
    "ZORA-def2-TZVPP": ("def2-TZVPP recontracted for ZORA, H–Kr", ("ZORA",)),
    "ZORA-def2-QZVPP": ("def2-QZVPP recontracted for ZORA, H–Kr", ("ZORA",)),
    "SARC-ZORA-TZVP": ("SARC-ZORA-TZVP all-electron for Rb–Rn and Ac–Lr (ZORA)", ("ZORA",)),
    "SARC-ZORA-TZVPP": ("SARC-ZORA-TZVPP all-electron for Rb–Rn and Ac–Lr (ZORA)", ("ZORA",)),
    "SARC2-ZORA-QZVP": ("SARC2-ZORA-QZVP, quadruple zeta for the lanthanides La–Lu (ZORA)", ("ZORA",)),
    # correlation-consistent, Douglas-Kroll contracted (Dunning, de Jong, Peterson)
    "cc-pVDZ-DK": ("Dunning cc-pVDZ-DK: H–Ar, Sc–Kr", ("DKH", "X2C")),
    "cc-pVTZ-DK": ("Dunning cc-pVTZ-DK: H–Ar, Sc–Kr, Y–Xe, Hf–Rn", ("DKH", "X2C")),
    "cc-pVQZ-DK": ("Dunning cc-pVQZ-DK: H–Ar, Sc–Kr, In–Xe, Tl–Rn", ("DKH", "X2C")),
    "cc-pwCVTZ-DK": ("Dunning cc-pwCVTZ-DK, core-valence: H–Be, Na–Mg, Ca–Zn, Y–Xe, Hf–Rn", ("DKH", "X2C")),
    # atomic natural orbitals (Roos et al.), H-Cm
    "ANO-RCC-DZP": ("ANO-RCC-DZP, double zeta, H–Cm", ("DKH", "X2C")),
    "ANO-RCC-TZP": ("ANO-RCC-TZP, triple zeta, H–Cm", ("DKH", "X2C")),
    "ANO-RCC-QZP": ("ANO-RCC-QZP, quadruple zeta, H–Cm", ("DKH", "X2C")),
    # non-relativistic contractions (light elements only)
    "cc-pVDZ": ("Dunning cc-pVDZ (non-relativistic contraction)", ("",)),
    "cc-pVTZ": ("Dunning cc-pVTZ (non-relativistic contraction)", ("",)),
    "cc-pVQZ": ("Dunning cc-pVQZ (non-relativistic contraction)", ("",)),
    "def2-SVP": ("def2-SVP (all-electron only up to Kr)", ("",)),
    "def2-TZVP": ("def2-TZVP (all-electron only up to Kr)", ("",)),
    "def2-QZVPP": ("def2-QZVPP (all-electron only up to Kr)", ("",)),
}


@dataclass
class OrcaJob:
    name: str
    atoms: list            # [(symbol, x, y, z)] in angstrom
    charge: int = 0
    multiplicity: int = 1
    basis: str = "x2c-TZVPall"
    relativistic: str = "X2C"
    method: str = "HF"
    nprocs: int = 1
    maxcore_mb: int = 2000
    tight: bool = True
    extra: str = ""

    def basis_plan(self):
        """(main basis keyword, {element: basis}) — SARC/SARC2 sets cover only heavy elements, so the light
        elements (H–Kr) get the matching recontracted def2 set and the heavy ones NewGTO lines."""
        b = self.basis
        if not b.startswith("SARC"):
            return b, {}
        ham = "DKH" if "DKH" in b else "ZORA"
        size = "QZVPP" if b.startswith("SARC2") else ("TZVPP" if b.endswith("TZVPP") else "TZVP")
        light = f"{ham}-def2-{size}"
        heavy = {}
        for sym, *_xyz in self.atoms:
            z = _ELEMENTS.index(sym) + 1 if sym in _ELEMENTS else 0
            if z <= 36:
                continue
            if b.startswith("SARC2"):
                heavy[sym] = b if 57 <= z <= 71 else f"SARC-{ham}-TZVPP"
            else:
                heavy[sym] = b
        return light, heavy

    def input_text(self) -> str:
        main, heavy = self.basis_plan()
        kw = [self.method]
        if self.relativistic:
            kw.append(self.relativistic)
        kw.append(main)
        if self.tight:
            kw.append("TightSCF")
        lines = [f"# {self.name}: prepared by CATRINA (all-electron basis; the .gbw is read by CATRINA)",
                 "! " + " ".join(kw) + (" " + self.extra.strip() if self.extra.strip() else "")]
        if self.relativistic:
            lines += ["%rel", "  FiniteNuc true", "end"]
        if heavy:
            lines += ["%basis"] + [f'  NewGTO {el} "{bs}" end' for el, bs in sorted(heavy.items())] + ["end"]
        if self.nprocs > 1:
            lines += [f"%pal nprocs {int(self.nprocs)} end"]
        lines += [f"%maxcore {int(self.maxcore_mb)}"]
        lines += [f"* xyz {int(self.charge)} {int(self.multiplicity)}"]
        lines += [f"  {s:<3s} {x:16.10f} {y:16.10f} {z:16.10f}" for s, x, y, z in self.atoms]
        lines += ["*", ""]
        return "\n".join(lines)


def read_xyz(path_or_text: str):
    """[(symbol, x, y, z)] from an .xyz file or pasted text (count/comment lines optional)."""
    p = Path(path_or_text)
    try:
        is_file = p.is_file()
    except OSError:
        is_file = False
    text = p.read_text(encoding="utf-8", errors="replace") if is_file else str(path_or_text)
    atoms = []
    for ln in text.splitlines():
        t = ln.replace(",", " ").split()
        if len(t) >= 4:
            try:
                x, y, z = float(t[1]), float(t[2]), float(t[3])
            except ValueError:
                continue
            sym = t[0].strip()
            if sym.isdigit():
                sym = _symbol(int(sym))
            sym = sym[:1].upper() + sym[1:].lower()
            atoms.append((sym, x, y, z))
    if not atoms:
        raise ValueError("No atoms found: each line needs a symbol and three coordinates (angstrom).")
    return atoms


_ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
             "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
             "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
             "Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()


def _symbol(z: int) -> str:
    return _ELEMENTS[z - 1] if 1 <= z <= len(_ELEMENTS) else "X"


def atomic_number(sym: str) -> int:
    return _ELEMENTS.index(sym) + 1 if sym in _ELEMENTS else 0


def electron_count(atoms, charge: int) -> int:
    return sum(atomic_number(s) for s, *_ in atoms) - int(charge)


def check_basis(atoms, basis: str, relativistic: str) -> list[str]:
    """Warnings about the basis/Hamiltonian choice for these elements."""
    warn = []
    zmax = max(atomic_number(s) for s, *_ in atoms)
    if basis.startswith(("DKH-def2", "ZORA-def2", "def2-")) and zmax > 36:
        warn.append(f"{basis} is all-electron only up to Kr; use a SARC or x2c-*all basis for the heavier "
                    "elements (CATRINA cannot use effective core potentials).")
    if basis.startswith("x2c-") and zmax > 86:
        warn.append("x2c-*all basis sets stop at Rn; choose ANO-RCC or SARC for heavier elements.")
    hams = BASIS_SETS.get(basis, ("", ()))[1]
    if hams and relativistic not in hams:
        warn.append(f"{basis} is contracted for {', '.join(h or 'non-relativistic' for h in hams)}, "
                    f"not for {relativistic or 'a non-relativistic'} Hamiltonian.")
    if not relativistic and zmax > 36:
        warn.append("Heavy elements need a relativistic Hamiltonian in ORCA (X2C recommended).")
    return warn


def find_orca(hint: str | None = None) -> Path | None:
    """The ORCA executable: the configured folder, $ORCA_DIR, or PATH."""
    names = ["orca.exe", "orca"] if sys.platform.startswith("win") else ["orca"]
    for d in [hint, os.environ.get("ORCA_DIR")]:
        if d:
            for n in names:
                p = Path(d) / n
                if p.is_file():
                    return p.resolve()
    for n in names:
        w = shutil.which(n)
        if w and "orca" in Path(w).name.lower():
            return Path(w).resolve()
    return None


def orca_tool(orca: Path, tool: str) -> Path | None:
    for n in (tool, tool + ".exe"):
        p = orca.parent / n
        if p.is_file():
            return p
    w = shutil.which(tool)
    return Path(w) if w else None
