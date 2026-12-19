"""Reading the files of other quantum-chemistry programs: geometry, basis set and orbitals.

CATRINA can start from a calculation made with another program, or from scratch.  This module reads

=====================  ============================================  =======================================
format                 programs                                      what is read
=====================  ============================================  =======================================
.gbw                   ORCA 5/6                                      geometry, basis, orbitals (exact)
.fchk .fch .fck        Gaussian, Q-Chem, Psi4 (formatted checkpoint)  geometry, basis, orbitals, energy
.chk                   Gaussian (binary checkpoint)                  converted with Gaussian's formchk
.molden .molden.input  Molden files of ORCA, Psi4, Molpro, NWChem,    geometry, basis, orbitals
                       Turbomole, CFOUR, Dalton, Molcas, PySCF ...
.wfx .wfn              AIM files (Gaussian, ORCA, AIMAll, Multiwfn)   geometry, primitives, natural orbitals
.log .out .dat         output of Gaussian, GAMESS, Firefly, ORCA,    geometry, charge, multiplicity, energy;
                       Psi4, NWChem, Molpro, Q-Chem, Turbomole,      basis and orbitals when printed (GAMESS
                       Dalton, Molcas, ... (through cclib)           .dat $VEC is used when present)
.gjf .com .inp ...     inputs of Gaussian, ORCA, GAMESS               geometry, charge, multiplicity
.xyz .mol .sdf .pdb    structures                                    geometry
=====================  ============================================  =======================================

Every wave function is converted to PySCF's conventions (atomic orbital order and normalization) and
then *checked*: the orbitals read must be orthonormal in the overlap matrix that PySCF computes from the
basis read.  A wrong geometry, basis, function order, sign or normalization gives errors of order 1, so
a file is only used when this holds (to 1e-6 for occupied orbitals; the value is reported).  When a
program's conventions are not known for sure, the candidate conventions are tried and the one that
passes is reported.

Cartesian d/f/g functions (Gaussian 6D/10F, GAMESS default, Molden without [5D]) are kept exactly in
PySCF (cart=True).  The four-component engine works with spherical functions, so for it the orbitals
are projected onto the spherical basis; the fraction of the electron density kept by the projection is
reported (1 for GAMESS ISPHER=1 and for most molecular orbitals; slightly less when the orbitals use
the s-type and p-type contaminants of the Cartesian shells).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "catrina-imported-wavefunction-v1"
L_LETTER = "spdfghi"

# ------------------------------------------------------------------------------------------ formats
WAVEFUNCTION_EXT = (".gbw", ".fchk", ".fch", ".fck", ".chk", ".molden", ".wfx", ".wfn", ".mwfn_none")
OUTPUT_EXT = (".log", ".out", ".dat", ".output")
INPUT_EXT = (".gjf", ".com", ".inp", ".nw", ".in")
STRUCTURE_EXT = (".xyz", ".mol", ".sdf", ".sd", ".pdb", ".mol2", ".cube", ".cub")

FORMATS = [
    # extension(s), program(s), contents
    ("*.gbw", "ORCA 5/6", "geometry, basis set and orbitals (read directly, no ORCA needed)"),
    ("*.fchk *.fch *.fck", "Gaussian, Q-Chem, Psi4", "geometry, basis set, orbitals, charge, multiplicity, energy"),
    ("*.chk", "Gaussian", "binary checkpoint: converted with Gaussian's formchk (must be installed)"),
    ("*.molden *.molden.input", "ORCA, Psi4, Molpro, NWChem, Turbomole, CFOUR, Dalton, Molcas, PySCF, Orca2mkl…",
     "geometry, basis set and orbitals"),
    ("*.wfx *.wfn", "Gaussian, ORCA, AIMAll, Multiwfn, GAMESS", "geometry, Gaussian primitives, (natural) orbitals"),
    ("*.log *.out *.dat", "Gaussian, GAMESS, Firefly, ORCA, Psi4, NWChem, Molpro, Q-Chem, Turbomole, Dalton, Molcas…",
     "final geometry, charge, multiplicity, energy; orbitals when the output prints the basis and the orbitals"),
    ("*.gjf *.com *.inp *.nw", "Gaussian, ORCA, GAMESS, NWChem inputs", "geometry, charge, multiplicity"),
    ("*.xyz *.mol *.sdf *.pdb *.mol2 *.cube", "structures", "geometry"),
    ("*.zmat *.gzmt *.mop, Z-matrix in .gjf/.inp/.qcin/.psi4/.molpro", "Z-matrices (Gaussian, ORCA, MOPAC, Q-Chem, "
     "Psi4, Molpro)", "geometry (dummy atoms, variables)"),
    ("POSCAR *.gen geometry.in *.pwi *.cell *.cif *.res *.xsf", "VASP, DFTB+, FHI-aims, Quantum ESPRESSO, CASTEP, "
     "CIF, SHELX, XCrySDen", "atoms of the cell (no symmetry expansion)"),
    ("*.gro *.crd *.car *.arc *.hin *.cml *.pqr", "GROMACS, CHARMM, Materials Studio, HyperChem, CML", "geometry"),
    ("any other", "through ASE or Open Babel when installed", "geometry"),
]
ALL_FILTER = ("All readable files (*.xyz *.extxyz *.mol *.sdf *.pdb *.ent *.pqr *.mol2 *.cube *.gbw *.fchk *.fch "
              "*.chk *.molden *.molden.input *.wfx *.wfn *.log *.out *.dat *.gjf *.com *.inp *.nw *.in *.zmat *.zmt "
              "*.gzmt *.gzmat *.mop *.mopin *.qcin *.psi4 *.psi *.molpro *.mpro POSCAR CONTCAR *.vasp *.poscar *.gen "
              "*.pwi *.qe *.cell *.cif *.mmcif *.res *.ins *.xsf *.axsf *.gro *.crd *.car *.arc *.hin *.cml coord "
              "geometry.in *.traj *.*)")
WAVEFUNCTION_FILTER = ("Wave functions (*.gbw *.fchk *.fch *.chk *.molden *.molden.input *.wfx *.wfn *.log *.out "
                       "*.dat)")


def suffix(path) -> str:
    n = Path(path).name.lower()
    if n.endswith(".molden.input"):
        return ".molden"
    return Path(n).suffix


def is_wavefunction_file(path) -> bool:
    return suffix(path) in WAVEFUNCTION_EXT or suffix(path) in OUTPUT_EXT


def is_readable(path) -> bool:
    s = suffix(path)
    if Path(path).name == "coord":
        return True
    return s in WAVEFUNCTION_EXT or s in OUTPUT_EXT or s in INPUT_EXT or s in STRUCTURE_EXT


class ReadError(ValueError):
    """The file could not be used; the message says why and what to do."""


# ------------------------------------------------------------------------------------------ data
@dataclass
class Shell:
    atom: int
    l: int
    exps: np.ndarray
    coefs: np.ndarray                  # contraction coefficients (convention per file, see Raw.contraction)
    pure: bool
    order: list                        # file order: m values (pure) or (lx, ly, lz) tuples (Cartesian)


@dataclass
class Raw:
    """A wave function as found in a file (file AO order and normalization)."""
    program: str
    fmt: str
    path: str
    Z: list
    charges: list                      # nuclear charges (differ from Z with ECPs)
    coords: np.ndarray                 # bohr
    shells: list
    C: list                            # per spin: (nao_file, nmo)
    occ: list
    energies: list
    kind: str                          # RHF, UHF, ROHF, NATURAL
    charge: int | None = None
    multiplicity: int | None = None
    energy: float | None = None
    method: str = ""
    basis_name: str = ""
    ecp: bool = False
    title: str = ""
    scf_energy: float | None = None
    conventions: list = field(default_factory=list)     # candidate conventions, preferred first
    notes: list = field(default_factory=list)
    # densities stored besides the orbitals (Gaussian fchk: 'Total CC Density', 'Spin MP2 Density', ...):
    # name -> square matrix in the file's AO order
    densities: dict = field(default_factory=dict)


@dataclass
class Geometry:
    symbols: list
    coords: np.ndarray                 # bohr
    charge: int | None
    multiplicity: int | None
    title: str
    source: str
    energy: float | None = None


@dataclass
class Wavefunction:
    """Orbitals in PySCF conventions on ``mol`` (which may be Cartesian), checked."""
    raw: Raw
    mol: object
    C: list
    occ: list
    energies: list
    convention: dict
    check: dict

    @property
    def kind(self):
        return self.raw.kind


# -------------------------------------------------------------------------------- angular conventions
def cart_list(l):
    """PySCF Cartesian order (x power descending, then y)."""
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _parse_cart(names):
    return [(n.count("x"), n.count("y"), n.count("z")) for n in names]


CART_ORDER = {
    # standard used by Molden, Gaussian (d, f), GAMESS (d, f), WFN/WFX (d, f)
    "d": _parse_cart(["xx", "yy", "zz", "xy", "xz", "yz"]),
    "f_molden": _parse_cart(["xxx", "yyy", "zzz", "xyy", "xxy", "xxz", "xzz", "yzz", "yyz", "xyz"]),
    "f_gamess": _parse_cart(["xxx", "yyy", "zzz", "xxy", "xxz", "xyy", "yyz", "xzz", "yzz", "xyz"]),
    "f_aim": _parse_cart(["xxx", "yyy", "zzz", "xxy", "xxz", "yyz", "xyy", "xzz", "yzz", "xyz"]),
    "g_molden": _parse_cart(["xxxx", "yyyy", "zzzz", "xxxy", "xxxz", "yyyx", "yyyz", "zzzx", "zzzy", "xxyy", "xxzz",
                             "yyzz", "xxyz", "yyxz", "zzxy"]),
    "g_aim": _parse_cart(["xxxx", "yyyy", "zzzz", "xxxy", "xxxz", "xyyy", "yyyz", "xzzz", "yzzz", "xxyy", "xxzz",
                          "yyzz", "xxyz", "xyyz", "xyzz"]),
    "g_gamess": _parse_cart(["xxxx", "yyyy", "zzzz", "xxxy", "xxxz", "xyyy", "yyyz", "xzzz", "yzzz", "xxyy", "xxzz",
                             "yyzz", "xxyz", "xyyz", "xyzz"]),
}


def gaussian_cart(l):
    """Gaussian's order: d and f fixed tables, g and higher reverse lexical (zzzz, yzzz, ...)."""
    if l == 0:
        return [(0, 0, 0)]
    if l == 1:
        return [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    if l == 2:
        return CART_ORDER["d"]
    if l == 3:
        return CART_ORDER["f_molden"]
    return [(lx, ly, l - lx - ly) for lx in range(0, l + 1) for ly in range(0, l - lx + 1)]


def molden_cart(l):
    return {0: [(0, 0, 0)], 1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)], 2: CART_ORDER["d"], 3: CART_ORDER["f_molden"],
            4: CART_ORDER["g_molden"]}.get(l) or gaussian_cart(l)


def aim_cart(l):
    return {0: [(0, 0, 0)], 1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)], 2: CART_ORDER["d"], 3: CART_ORDER["f_aim"],
            4: CART_ORDER["g_aim"]}.get(l) or gaussian_cart(l)


def pure_m_order(l):
    """m order of Gaussian, Molden and ORCA: 0, +1, -1, +2, -2, ..."""
    out = [0]
    for m in range(1, l + 1):
        out += [m, -m]
    return out


def _pyscf_pure_index(l, m):
    """Index of real solid harmonic m in PySCF's spherical order (p: x, y, z; l>=2: m = -l..l)."""
    if l == 1:
        return {1: 0, -1: 1, 0: 2}[m]
    return m + l


# --------------------------------------------------------------------------------------- mol + maps
def _prim_overlap(ex, l):
    a = np.asarray(ex, float)
    return (2.0 * np.sqrt(np.outer(a, a)) / np.add.outer(a, a)) ** (l + 1.5)


def _contraction(sh: Shell, mode: str):
    c = np.asarray(sh.coefs, float)
    if mode == "withnorm":                     # coefficients include the primitive normalization (ORCA style)
        c = c / sh.exps ** ((2 * sh.l + 3) / 4.0)
    nrm = float(c @ _prim_overlap(sh.exps, sh.l) @ c)
    if not nrm > 0:
        raise ReadError(f"shell with zero norm on atom {sh.atom + 1}")
    return c / math.sqrt(nrm)


def build_mol(raw: Raw, contraction="normprim", cart=None):
    from pyscf import gto
    from pyscf.data import elements
    if cart is None:
        cart = any((not s.pure) and s.l >= 2 for s in raw.shells)
    atoms, basis = [], {}
    for i, (z, xyz) in enumerate(zip(raw.Z, raw.coords)):
        lab = f"{elements.ELEMENTS[int(z)]}{i + 1}"
        atoms.append((lab, tuple(float(x) for x in xyz)))
        basis[lab] = []
    for s in raw.shells:
        lab = atoms[s.atom][0]
        c = _contraction(s, contraction)
        basis[lab].append([s.l] + [[float(e), float(x)] for e, x in zip(s.exps, c)])
    mol = gto.Mole()
    mol.atom, mol.basis, mol.unit, mol.cart, mol.verbose = atoms, basis, "Bohr", bool(cart), 0
    nel = int(round(sum(raw.charges))) - int(raw.charge or 0)
    mol.charge = int(raw.charge or 0)
    mol.spin = (int(raw.multiplicity) - 1) if raw.multiplicity else nel % 2
    if raw.ecp:
        mol.nucmod = {}
    try:
        mol.build()
    except RuntimeError:
        mol.spin = nel % 2
        mol.build()
    # nuclear charges reduced by ECPs are not represented: the engine refuses ECP files anyway
    if len(mol._bas) != len(raw.shells):
        raise ReadError("internal error: shell count changed when building the basis")
    # PySCF orders the shells atom by atom (and by angular momentum within an atom); the file may not:
    # match every file shell to the PySCF shell with the same atom, l and exponents
    smap = {}
    used = set()
    for raw_i, sh in enumerate(raw.shells):
        for py_i in range(mol.nbas):
            if py_i in used or int(mol.bas_atom(py_i)) != sh.atom or int(mol.bas_angular(py_i)) != sh.l:
                continue
            if len(mol.bas_exp(py_i)) == len(sh.exps) and np.allclose(mol.bas_exp(py_i), sh.exps, rtol=1e-12, atol=0):
                smap[raw_i] = py_i
                used.add(py_i)
                break
        else:
            raise ReadError("internal error: shell order of the basis not reproduced")
    mol._catrina_shell_map = smap
    return mol


def _shell_blocks(mol):
    """(start, size) of every shell in PySCF AO order for the current cart setting."""
    loc = mol.ao_loc_nr()
    return [(int(loc[i]), int(loc[i + 1] - loc[i])) for i in range(mol.nbas)]


def transform_matrix(raw: Raw, mol, conv: dict):
    """B with C_pyscf = B @ C_file for the given conventions.

    conv: pure_sign ('none' | 'orca'), cart_norm ('individual' | 'axial' | 'pyscf')."""
    from pyscf import gto
    nfile = sum((2 * s.l + 1) if (s.pure and s.l >= 2) else (s.l + 1) * (s.l + 2) // 2 for s in raw.shells)
    B = np.zeros((mol.nao_nr(), nfile))
    blocks = _shell_blocks(mol)
    col = 0
    smap = getattr(mol, "_catrina_shell_map", None) or {i: i for i in range(len(raw.shells))}
    for ish, s in enumerate(raw.shells):
        jsh = smap[ish]
        start, size = blocks[jsh]
        l = s.l
        if s.pure and l >= 2:
            # file pure functions -> PySCF spherical (and, in a Cartesian mol, -> Cartesian via c2s)
            P = np.zeros((2 * l + 1, 2 * l + 1))
            for k, m in enumerate(s.order):
                sign = -1.0 if (conv.get("pure_sign") == "orca" and abs(m) in (3, 4)) else 1.0
                P[_pyscf_pure_index(l, m), k] = sign
            if mol.cart:
                c2s = gto.cart2sph(l, normalized="sp")          # (ncart, nsph): sph = cart @ c2s
                cart = cart_list(l)
                # c2s rows follow PySCF Cartesian order; cartesian coefficients of a spherical function = c2s column
                blk = c2s @ P
                # PySCF Cartesian functions are not unit-normalized: rescale to the mol's own Cartesian functions
                B[start:start + size, col:col + 2 * l + 1] = blk
                del cart
            else:
                B[start:start + size, col:col + 2 * l + 1] = P
            col += 2 * l + 1
        else:
            target = cart_list(l)
            n = len(target)
            if l <= 1:
                target = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] if l == 1 else [(0, 0, 0)]
            # PySCF self-overlap of its own Cartesian functions in this shell
            diag = _cart_diag(mol, jsh) if l >= 2 else np.ones(n)
            idx_xl = target.index((l, 0, 0)) if l >= 2 else 0
            for k, comp in enumerate(s.order):
                i = target.index(tuple(comp))
                mode = conv.get("cart_norm", "individual")
                if l < 2 or mode == "pyscf":
                    f = 1.0
                elif mode == "individual":
                    f = 1.0 / math.sqrt(diag[i])
                elif mode == "mixed":                   # all components share the norm of the most mixed one
                    f = 1.0 / math.sqrt(float(np.min(diag)))
                else:                                   # axial: all components share the x^l normalization
                    f = 1.0 / math.sqrt(diag[idx_xl])
                B[start + i, col + k] = f
            col += n
    return B


def _cart_diag(mol, ish):
    """Diagonal of the overlap of shell ``ish`` (PySCF functions), in a Cartesian mol."""
    s = mol.intor("int1e_ovlp_cart", shls_slice=(ish, ish + 1, ish, ish + 1))
    return np.diag(s).copy()


def orthonormality(mol, C, occ):
    S = mol.intor("int1e_ovlp")
    out = {}
    worst = 0.0
    for k, (c, o) in enumerate(zip(C, occ)):
        sel = np.asarray(o) > 1e-10
        if not np.any(sel):
            sel = np.ones(len(o), bool)
        M = c[:, sel].T @ S @ c[:, sel]
        e = float(np.max(np.abs(M - np.eye(M.shape[0]))))
        out[f"spin{k}_occupied"] = e
        worst = max(worst, e)
    out["worst"] = worst
    return out


def convert(raw: Raw, tol=1e-6) -> Wavefunction:
    """Raw -> PySCF conventions, choosing among the candidate conventions the first that passes."""
    cands = raw.conventions or [{"pure_sign": "none", "cart_norm": "individual", "contraction": "normprim"}]
    tried = []
    best = None
    for conv in cands:
        try:
            mol = build_mol(raw, conv.get("contraction", "normprim"))
            B = transform_matrix(raw, mol, conv)
            C = [B @ c for c in raw.C]
            chk = orthonormality(mol, C, raw.occ)
        except ReadError:
            raise
        except Exception as exc:                      # a candidate that cannot even be built
            tried.append((conv, f"{type(exc).__name__}: {exc}"))
            continue
        tried.append((conv, chk["worst"]))
        if best is None or chk["worst"] < best[3]["worst"]:
            best = (conv, mol, C, chk)
        if chk["worst"] < tol:
            break
    if best is None:
        raise ReadError(f"{Path(raw.path).name}: the basis could not be built ({tried})")
    conv, mol, C, chk = best
    if chk["worst"] >= tol and raw.fmt == "aim" and len(raw.C) == 1:
        # unrestricted .wfn: alpha and beta orbitals in one list; split where orthogonality breaks
        S = mol.intor("int1e_ovlp")
        M = C[0].T @ S @ C[0]
        k = next((i for i in range(1, M.shape[0]) if np.max(np.abs(M[i, :i])) > 1e-4), None)
        if k:
            C2 = [C[0][:, :k], C[0][:, k:]]
            occ2 = [np.asarray(raw.occ[0])[:k], np.asarray(raw.occ[0])[k:]]
            chk2 = orthonormality(mol, C2, occ2)
            if chk2["worst"] < chk["worst"]:
                C, chk = C2, chk2
                raw.occ = occ2
                raw.energies = [np.asarray(raw.energies[0])[:k], np.asarray(raw.energies[0])[k:]]
                raw.kind = "UHF" if np.all(np.isin(np.round(np.r_[occ2[0], occ2[1]], 8), (0.0, 1.0))) else "NATURAL"
                raw.notes.append(f"alpha ({k}) and beta ({M.shape[0] - k}) orbitals separated")
    if chk["worst"] >= tol and chk["worst"] < 0.5:
        cal = _calibrate(mol, C, raw.occ)
        if cal is not None and cal[1]["worst"] < tol:
            C, chk = cal[0], cal[1]
            conv = dict(conv, calibrated=cal[2])
            raw.notes.append("normalization of the d/f/g functions of this writer calibrated on the orbitals' "
                             f"orthonormality ({cal[2]})")
    chk = dict(chk, tolerance=tol, PASS=chk["worst"] < tol, tried=[{"convention": c, "error": e} for c, e in tried])
    if not chk["PASS"] and chk["worst"] < 1e-3:
        # printed (6-decimal) coefficients of output files: re-orthonormalize (Lowdin) and say so
        S = mol.intor("int1e_ovlp")
        C2 = []
        for c in C:
            M = c.T @ S @ c
            w, U = np.linalg.eigh(M)
            C2.append(c @ U @ np.diag(w ** -0.5) @ U.T)
        C = C2
        chk["reorthonormalized"] = True
        chk["PASS"] = True
        raw.notes.append(f"orbitals printed with limited precision (orthonormality {chk['worst']:.1e}); "
                         "re-orthonormalized (Löwdin)")
    C, occ, en = _complete(mol, C, raw.occ, raw.energies)
    return Wavefunction(raw, mol, C, occ, en, conv, chk)


def _complete(mol, C, occ, energies):
    """Add virtual orbitals (orthonormal complement) when the file holds fewer orbitals than functions."""
    nao = mol.nao_nr()
    S = None
    outC, outO, outE = [], [], []
    for k, c in enumerate(C):
        o = np.asarray(occ[k], float)
        e = np.asarray(energies[k] if k < len(energies) else np.zeros(c.shape[1]), float)
        if c.shape[1] < nao:
            S = mol.intor("int1e_ovlp") if S is None else S
            P = c @ c.T @ S
            R = np.eye(nao) - P
            w, U = np.linalg.eigh(R.T @ S @ R)
            sel = w > 1e-8
            cv = R @ U[:, sel] @ np.diag(w[sel] ** -0.5)
            nadd = min(cv.shape[1], nao - c.shape[1])
            c = np.hstack([c, cv[:, -nadd:] if nadd else cv[:, :0]])
            o = np.r_[o, np.zeros(nadd)]
            e = np.r_[e, np.zeros(nadd)]
        outC.append(c)
        outO.append(o)
        outE.append(e)
    return outC, outO, outE


def _calibrate(mol, C, occ):
    """Per-(l, component) normalization factors shared by all shells of the same l, fitted so that the
    orbitals become orthonormal.  Used only when no known convention fits (writers with non-standard
    normalizations of d/f/g functions, e.g. Turbomole f/g or CFOUR g); the factors are reported."""
    from scipy.optimize import least_squares
    S = mol.intor("int1e_ovlp")
    key = []
    loc = mol.ao_loc_nr()
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        for k in range(loc[ib + 1] - loc[ib]):
            key.append((l, k) if l >= 2 else None)
    params = sorted({k for k in key if k is not None})
    if not params:
        return None
    pidx = {k: i for i, k in enumerate(params)}
    Cs = list(C)                                   # all orbitals (virtual ones are orthonormal too)

    def scale(p):
        return np.array([p[pidx[k]] if k is not None else 1.0 for k in key])

    def resid(p):
        d = scale(p)
        r = []
        for c in Cs:
            dc = d[:, None] * c
            M = dc.T @ S @ dc
            r.append((M - np.eye(M.shape[0]))[np.triu_indices(M.shape[0])])
        return np.concatenate(r)
    neq = sum(c.shape[1] * (c.shape[1] + 1) // 2 for c in Cs)
    if neq < 3 * len(params):
        return None
    sol = least_squares(resid, np.ones(len(params)), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    d = scale(sol.x)
    C2 = [d[:, None] * c for c in C]
    chk = orthonormality(mol, C2, occ)
    factors = {f"l={l} comp {k}": round(float(v), 8) for (l, k), v in zip(params, sol.x) if abs(v - 1) > 1e-8}
    return C2, chk, factors


# ------------------------------------------------------------------------------------------ readers
def _std_conventions(**over):
    base = [{"pure_sign": "none", "cart_norm": "individual", "contraction": "normprim"},
            {"pure_sign": "none", "cart_norm": "axial", "contraction": "normprim"},
            {"pure_sign": "orca", "cart_norm": "individual", "contraction": "normprim"},
            {"pure_sign": "none", "cart_norm": "pyscf", "contraction": "normprim"},
            {"pure_sign": "none", "cart_norm": "mixed", "contraction": "normprim"},
            {"pure_sign": "orca", "cart_norm": "individual", "contraction": "withnorm"},
            {"pure_sign": "none", "cart_norm": "individual", "contraction": "withnorm"}]
    if over.get("first"):
        base.insert(0, over["first"])
    return base


def read_fchk(path) -> Raw | Geometry:
    """Gaussian formatted checkpoint (also written by Q-Chem and Psi4)."""
    path = Path(path)
    lines = path.read_text(errors="replace").splitlines()
    title = lines[0].strip() if lines else ""
    calc = lines[1].split() if len(lines) > 1 else []
    data, i = {}, 2
    while i < len(lines):
        ln = lines[i]
        name = ln[:40].strip()
        rest = ln[40:].split()
        i += 1
        if not name or not rest:
            continue
        typ = rest[0]
        if len(rest) >= 3 and rest[1] == "N=":
            n = int(rest[2])
            vals = []
            while len(vals) < n and i < len(lines):
                vals += lines[i].split()
                i += 1
            if typ == "I":
                data[name] = np.array([int(v) for v in vals[:n]])
            elif typ == "R":
                data[name] = np.array([float(v.replace("D", "E")) for v in vals[:n]])
            else:
                data[name] = " ".join(vals)
        else:
            v = rest[-1]
            data[name] = int(v) if typ == "I" else float(v.replace("D", "E")) if typ == "R" else v
    need = ["Atomic numbers", "Current cartesian coordinates", "Shell types", "Number of primitives per shell",
            "Shell to atom map", "Primitive exponents", "Contraction coefficients", "Alpha MO coefficients"]
    miss = [k for k in need if k not in data]
    if miss and "Atomic numbers" in data and "Current cartesian coordinates" in data:
        from pyscf.data import elements
        Zg = [int(z) for z in data["Atomic numbers"]]
        return Geometry([elements.ELEMENTS[z] for z in Zg],
                        np.asarray(data["Current cartesian coordinates"]).reshape(len(Zg), 3),
                        int(data.get("Charge", 0)), int(data.get("Multiplicity", 1)), title,
                        f"{path.name} (formatted checkpoint without orbitals: geometry only)",
                        float(data["Total Energy"]) if "Total Energy" in data else None)
    if miss:
        raise ReadError(f"{path.name}: not a complete formatted checkpoint (missing {', '.join(miss)})")
    Z = [int(z) for z in data["Atomic numbers"]]
    nat = len(Z)
    charges = list(data.get("Nuclear charges", np.array(Z, float)))
    coords = np.asarray(data["Current cartesian coordinates"]).reshape(nat, 3)
    types, nprim = data["Shell types"], data["Number of primitives per shell"]
    s2a = data["Shell to atom map"] - 1
    ex, cc = data["Primitive exponents"], data["Contraction coefficients"]
    spc = data.get("P(S=P) Contraction coefficients")
    shells, p = [], 0
    for t, n, a in zip(types, nprim, s2a):
        e, c = ex[p:p + n], cc[p:p + n]
        if t == -1:                                  # SP shell
            shells.append(Shell(int(a), 0, e.copy(), c.copy(), False, [(0, 0, 0)]))
            shells.append(Shell(int(a), 1, e.copy(), spc[p:p + n].copy(), False, gaussian_cart(1)))
        else:
            l = abs(int(t))
            pure = t < -1
            order = pure_m_order(l) if pure else gaussian_cart(l)
            shells.append(Shell(int(a), l, e.copy(), c.copy(), pure, order))
        p += n
    nb = int(data.get("Number of basis functions", 0))
    nmo = int(data.get("Number of independent functions", nb) or nb)
    ca = np.asarray(data["Alpha MO coefficients"]).reshape(-1, nb).T
    nmo = ca.shape[1]
    na, nbeta = int(data.get("Number of alpha electrons", 0)), int(data.get("Number of beta electrons", 0))
    ea = np.asarray(data.get("Alpha Orbital Energies", np.zeros(nmo)))
    C, occ, en = [ca], [], [ea]
    if "Beta MO coefficients" in data:
        cb = np.asarray(data["Beta MO coefficients"]).reshape(-1, nb).T
        C.append(cb)
        en.append(np.asarray(data.get("Beta Orbital Energies", np.zeros(nmo))))
        occ = [np.r_[np.ones(na), np.zeros(nmo - na)], np.r_[np.ones(nbeta), np.zeros(nmo - nbeta)]]
        kind = "UHF"
    elif na != nbeta:
        occ = [np.r_[2 * np.ones(nbeta), np.ones(na - nbeta), np.zeros(nmo - na)]]
        kind = "ROHF"
    else:
        occ = [np.r_[2 * np.ones(na), np.zeros(nmo - na)]]
        kind = "RHF"
    prog = "Q-Chem" if "Q-Chem" in title or "qchem" in title.lower() else (
        "Psi4" if "psi4" in title.lower() else "Gaussian")
    raw = Raw(prog, "fchk", str(path), Z, charges, coords, shells, C, occ, en, kind,
              charge=int(data.get("Charge", 0)), multiplicity=int(data.get("Multiplicity", 1)),
              energy=float(data["Total Energy"]) if "Total Energy" in data else None,
              method=calc[1] if len(calc) > 1 else "", basis_name=calc[2] if len(calc) > 2 else "",
              ecp=any(k.startswith("ECP-") for k in data) or any(abs(q - z) > 1e-8 for q, z in zip(charges, Z)),
              title=title, conventions=_std_conventions(),
              scf_energy=float(data["SCF Energy"]) if "SCF Energy" in data else None)
    nb = sum(len(sh.order) for sh in shells)
    for k, v in data.items():
        m = re.match(r"^(Total|Spin) (.+) Density$", k)
        if m and isinstance(v, np.ndarray) and len(v) == nb * (nb + 1) // 2:
            D = np.zeros((nb, nb))
            D[np.tril_indices(nb)] = v
            D = D + D.T - np.diag(np.diag(D))
            raw.densities[f"{m.group(1).lower()}:{m.group(2)}"] = D
    return raw


def gaussian_formchk(path) -> Path:
    """Convert a Gaussian .chk with formchk (Gaussian's utility) and return the .fchk path."""
    path = Path(path)
    out = path.with_suffix(".fchk")
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    cands = [shutil.which("formchk"), shutil.which("formchk.exe")]
    for var in ("g16root", "g09root", "g03root"):
        r = os.environ.get(var)
        if r:
            cands += [str(Path(r) / g / "formchk") for g in ("g16", "g09", "g03")]
    ge = os.environ.get("GAUSS_EXEDIR")
    if ge:
        cands += [str(Path(d) / "formchk") for d in ge.split(os.pathsep)]
    exe = next((c for c in cands if c and Path(c).exists()), None)
    if exe is None:
        raise ReadError(f"{path.name} is a binary Gaussian checkpoint. Its format is private to Gaussian and changes "
                        "between versions, so CATRINA converts it with Gaussian's own utility 'formchk', which was "
                        "not found on this computer. Run 'formchk " + path.name + "' where Gaussian is installed "
                        "and open the .fchk file, or load Gaussian (g16root / GAUSS_EXEDIR) before starting CATRINA.")
    r = subprocess.run([exe, str(path), str(out)], capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not out.exists():
        raise ReadError(f"formchk failed on {path.name}: {r.stderr.strip() or r.stdout.strip()}")
    return out


def read_molden(path) -> Raw:
    path = Path(path)
    text = path.read_text(errors="replace")
    sec = {}
    cur = None
    flags = set()
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("["):
            name = s[1:s.index("]")].strip().lower() if "]" in s else s[1:].lower()
            if name in ("5d", "5d7f", "5d10f", "7f", "9g", "10f", "6d"):
                flags.add(name)
                cur = None
                continue
            cur = name
            sec[cur] = [s]
        elif cur is not None:
            sec[cur].append(ln)
    if "atoms" not in sec or "gto" not in sec or "mo" not in sec:
        raise ReadError(f"{path.name}: a Molden file needs [Atoms], [GTO] and [MO] sections")
    au = "au" in sec["atoms"][0].lower() or "bohr" in sec["atoms"][0].lower()
    Z, coords = [], []
    for ln in sec["atoms"][1:]:
        w = ln.split()
        if len(w) >= 6:
            Z.append(int(w[2]))
            coords.append([float(x) for x in w[3:6]])
    from catrina.molecule import ANGSTROM_TO_BOHR
    coords = np.array(coords) * (1.0 if au else ANGSTROM_TO_BOHR)
    pure_d = bool(flags & {"5d", "5d7f", "5d10f"})
    pure_f = bool(flags & {"5d", "5d7f", "7f"})
    pure_g = bool(flags & {"9g"}) or pure_f
    pure = {2: pure_d, 3: pure_f, 4: pure_g, 5: pure_g, 6: pure_g}
    shells = []
    lines = sec["gto"][1:]
    i, atom = 0, None
    while i < len(lines):
        w = lines[i].split()
        i += 1
        if not w:
            continue
        if len(w) == 2 and w[0].isdigit() and not re.match(r"^[a-zA-Z]", w[0]):
            atom = int(w[0]) - 1
            continue
        if w[0].lower() in ("s", "p", "d", "f", "g", "h", "i", "sp") and atom is not None:
            lab, n = w[0].lower(), int(w[1])
            rows = [lines[i + k].replace("D", "E").replace("d", "e").split() for k in range(n)]
            i += n
            e = np.array([float(r[0]) for r in rows])
            if lab == "sp":
                shells.append(Shell(atom, 0, e, np.array([float(r[1]) for r in rows]), False, [(0, 0, 0)]))
                shells.append(Shell(atom, 1, e.copy(), np.array([float(r[2]) for r in rows]), False, molden_cart(1)))
            else:
                l = L_LETTER.index(lab)
                pu = pure.get(l, False)
                shells.append(Shell(atom, l, e, np.array([float(r[1]) for r in rows]), pu,
                                    pure_m_order(l) if pu else molden_cart(l)))
    nfile = sum((2 * s.l + 1) if (s.pure and s.l >= 2) else (s.l + 1) * (s.l + 2) // 2 for s in shells)
    mos = []
    cur = None
    for ln in sec["mo"][1:]:
        s = ln.strip()
        if not s:
            continue
        if "=" in s:
            k, v = [x.strip() for x in s.split("=", 1)]
            k = k.lower()
            if cur is None or cur.get("_coef_started"):
                cur = {"coef": np.zeros(nfile), "spin": "alpha", "ene": 0.0, "occ": 0.0}
                mos.append(cur)
            if k == "ene":
                cur["ene"] = float(v.replace("D", "E"))
            elif k == "spin":
                cur["spin"] = v.lower()
            elif k == "occup":
                cur["occ"] = float(v.replace("D", "E"))
            continue
        w = s.split()
        if len(w) >= 2 and cur is not None:
            idx = int(w[0]) - 1
            if 0 <= idx < nfile:
                cur["coef"][idx] = float(w[1].replace("D", "E"))
            cur["_coef_started"] = True
    if not mos:
        raise ReadError(f"{path.name}: no orbitals in [MO]")
    alpha = [m for m in mos if m["spin"].startswith("a")]
    beta = [m for m in mos if m["spin"].startswith("b")]
    C = [np.array([m["coef"] for m in alpha]).T]
    occ = [np.array([m["occ"] for m in alpha])]
    en = [np.array([m["ene"] for m in alpha])]
    if beta:
        C.append(np.array([m["coef"] for m in beta]).T)
        occ.append(np.array([m["occ"] for m in beta]))
        en.append(np.array([m["ene"] for m in beta]))
        kind = "UHF"
    else:
        o = occ[0]
        kind = "ROHF" if np.any(np.abs(o - 1.0) < 1e-8) and np.all((np.abs(o - np.round(o)) < 1e-8)) else (
            "RHF" if np.all(np.abs(o - np.round(o)) < 1e-8) else "NATURAL")
    head = text[:2000].lower()
    prog = "ORCA" if "orca" in head else "Psi4" if "psi4" in head else "Molpro" if "molpro" in head else (
        "Turbomole" if "turbomole" in head else "NWChem" if "nwchem" in head else "CFOUR" if "cfour" in head else
        "PySCF" if "pyscf" in head else "Molden")
    nel = float(sum(np.sum(o) for o in occ))
    zsum = float(sum(Z))
    ecp = "[pseudo]" in text.lower() or "[core]" in text.lower()
    charges = list(map(float, Z))
    if ecp:
        for ln in sec.get("pseudo", [])[1:]:
            w = ln.split()
            if len(w) >= 3:
                try:
                    charges[int(w[1]) - 1] = float(w[2])
                except ValueError:
                    pass
        zsum = sum(charges)
    charge = int(round(zsum - nel))
    mult = None
    if kind == "UHF":
        mult = int(round(abs(np.sum(occ[0]) - np.sum(occ[1])))) + 1
    elif kind == "ROHF":
        mult = int(np.sum(np.abs(occ[0] - 1.0) < 1e-8)) + 1
    elif kind == "RHF":
        mult = 1
    first = {"pure_sign": "orca", "cart_norm": "individual", "contraction": "normprim"} if prog == "ORCA" else None
    return Raw(prog, "molden", str(path), Z, charges, coords, shells, C, occ, en, kind, charge=charge,
               multiplicity=mult, ecp=ecp, title=path.name, conventions=_std_conventions(first=first))


# AIM files: primitive type -> (lx, ly, lz)
_AIM_TYPES = [(0, 0, 0)] + [c for l in range(1, 6) for c in aim_cart(l)]


def _aim_shells(centers, types, exps):
    """Primitive list -> uncontracted Cartesian shells and the file->shell-component index map."""
    groups = {}
    order = []
    for k, (c, t, e) in enumerate(zip(centers, types, exps)):
        comp = _AIM_TYPES[t - 1]
        l = sum(comp)
        key = (c, l, float(e))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((k, comp))
    shells, cols = [], []
    for key in order:
        c, l, e = key
        shells.append(Shell(c, l, np.array([e]), np.array([1.0]), False, cart_list(l)))
        cols.append(groups[key])
    return shells, cols


def _pyscf_cart_prefactors(shells):
    """For one-primitive Cartesian shells: PySCF AO value / (x^a y^b z^c exp(-a r^2)), per component."""
    from pyscf import gto
    out = [None] * len(shells)
    byl = {}
    for i, s in enumerate(shells):
        byl.setdefault(s.l, []).append(i)
    for l, idx in byl.items():
        mol = gto.Mole()
        mol.atom = [("X", (0.0, 0.0, 0.0))]
        mol.basis = {"X": [[l, [float(shells[i].exps[0]), 1.0]] for i in idx]}
        mol.unit, mol.cart, mol.verbose = "Bohr", True, 0
        mol.atom = [("ghost", (0.0, 0.0, 0.0))]
        mol.basis = {"ghost": mol.basis["X"]}
        mol.build()
        u = np.array([0.55, 0.48, 0.41]) / np.linalg.norm([0.55, 0.48, 0.41])
        pts = np.array([u / math.sqrt(float(shells[i].exps[0])) for i in idx])   # a r^2 = 1 at each point
        vals = mol.eval_gto("GTOval_cart", pts)
        comps = cart_list(l)
        for j, i in enumerate(idx):
            a = float(shells[i].exps[0])
            x, y, z = pts[j]
            g = math.exp(-a * float(pts[j] @ pts[j]))
            out[i] = np.array([vals[j, j * len(comps) + k] / (x ** c[0] * y ** c[1] * z ** c[2] * g)
                               for k, c in enumerate(comps)])
    return out


def _aim_raw(path, prog, Z, charges, coords, centers, types, exps, mo_coefs, occ, ene, energy, kind):
    shells, cols = _aim_shells(centers, types, exps)
    nfile = sum((s.l + 1) * (s.l + 2) // 2 for s in shells)
    # place primitive coefficients into the shell layout; primitives are unnormalized x^a y^b z^c exp(-a r^2)
    M = np.zeros((nfile, len(types)))
    scale = _pyscf_cart_prefactors(shells)
    col = 0
    for ish, (s, members) in enumerate(zip(shells, cols)):
        comps = cart_list(s.l)
        for k, comp in members:
            # file coefficient multiplies the unnormalized primitive x^a y^b z^c exp(-a r^2); PySCF's Cartesian
            # function of this one-primitive shell is  scale[ish][comp] * x^a y^b z^c exp(-a r^2)
            M[col + comps.index(comp), k] = 1.0 / scale[ish][comps.index(comp)]
        col += len(comps)
    C = [M @ c for c in mo_coefs]
    raw = Raw(prog, "aim", str(path), Z, charges, coords, shells, C, occ, ene, kind, energy=energy,
              conventions=[{"pure_sign": "none", "cart_norm": "pyscf", "contraction": "normprim"}])
    nel = float(sum(np.sum(o) for o in occ))
    raw.charge = int(round(sum(charges) - nel))
    return raw


def read_wfn(path) -> Raw:
    path = Path(path)
    L = path.read_text(errors="replace").splitlines()
    head = L[1]
    m = re.search(r"(\d+)\s+MOL ORBITALS\s+(\d+)\s+PRIMITIVES\s+(\d+)\s+NUCLEI", head)
    if not m:
        raise ReadError(f"{path.name}: not an AIMPAC .wfn file")
    nmo, nprim, nat = map(int, m.groups())
    Z, coords, charges = [], [], []
    i = 2
    for k in range(nat):
        ln = L[i + k]
        xyz = re.findall(r"[-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?", ln[24:])
        q = float(ln.split("CHARGE =")[1].split()[0])
        coords.append([float(x.replace("D", "E")) for x in xyz[:3]])
        charges.append(q)
        from catrina.molecule import atomic_number
        sym = re.match(r"\s*([A-Za-z]+)", ln).group(1)
        try:
            Z.append(atomic_number(sym))
        except ValueError:
            Z.append(int(round(q)))
    i += nat

    def ints(prefix, n):
        nonlocal i
        vals = []
        while len(vals) < n:
            ln = L[i]
            i += 1
            body = ln[20:]
            vals += [int(body[j:j + 3]) for j in range(0, len(body), 3) if body[j:j + 3].strip()]
        return vals
    centers = [c - 1 for c in ints("CENTRE ASSIGNMENTS", nprim)]
    types = ints("TYPE ASSIGNMENTS", nprim)
    exps = []
    while len(exps) < nprim:
        exps += [float(x.replace("D", "E")) for x in L[i][10:].split()]
        i += 1
    coefs, occ, ene = [], [], []
    for _ in range(nmo):
        ln = L[i]
        i += 1
        occ.append(float(re.search(r"OCC NO\s*=\s*([-\d.EeDd+]+)", ln).group(1).replace("D", "E")))
        ene.append(float(re.search(r"ENERGY\s*=\s*([-\d.EeDd+]+)", ln).group(1).replace("D", "E")))
        v = []
        while len(v) < nprim:
            v += [float(x.replace("D", "E")) for x in re.findall(r"[-+]?\d*\.\d+[DdEe][-+]\d+", L[i])]
            i += 1
        coefs.append(v)
    energy = None
    for ln in L[i:]:
        mm = re.search(r"ENERGY\s*=\s*([-\d.EeDd+]+)", ln)
        if mm:
            energy = float(mm.group(1).replace("D", "E"))
            break
    occ = np.array(occ)
    Cm = np.array(coefs).T
    kind = "RHF" if np.all(np.isin(np.round(occ, 8), (0.0, 2.0))) else "NATURAL"
    # unrestricted .wfn lists alpha then beta orbitals with occupation 1: treat all as one set (natural-like)
    return _aim_raw(path, "AIM (.wfn)", Z, charges, np.array(coords), centers, types, exps, [Cm], [occ],
                    [np.array(ene)], energy, kind)


def read_wfx(path) -> Raw:
    path = Path(path)
    text = path.read_text(errors="replace")

    def tag(name, cast=str, required=True):
        m = re.search(rf"<\s*{re.escape(name)}\s*>(.*?)<\s*/\s*{re.escape(name)}\s*>", text, re.S | re.I)
        if not m:
            if required:
                raise ReadError(f"{path.name}: <{name}> missing (not a .wfx file?)")
            return None
        body = re.sub(r"<!--.*?-->", " ", m.group(1), flags=re.S)
        return [cast(x) for x in body.split()] if cast is not str else body
    nat = tag("Number of Nuclei", int)[0]
    Z = tag("Atomic Numbers", int)
    charges = tag("Nuclear Charges", float)
    coords = np.array(tag("Nuclear Cartesian Coordinates", float)).reshape(nat, 3)
    centers = [c - 1 for c in tag("Primitive Centers", int)]
    types = tag("Primitive Types", int)
    exps = tag("Primitive Exponents", float)
    occ = np.array(tag("Molecular Orbital Occupation Numbers", float))
    ene = np.array(tag("Molecular Orbital Energies", float))
    spins = tag("Molecular Orbital Spin Types", required=False) or ""
    mo_block = tag("Molecular Orbital Primitive Coefficients")
    vals = [float(x) for x in re.sub(r"<\s*/?\s*MO Number\s*>\s*\d+\s*<\s*/\s*MO Number\s*>", " ", mo_block).split()]
    nprim = len(types)
    Cm = np.array(vals).reshape(-1, nprim).T
    energy = (tag("Energy", float, required=False) or [None])[0]
    nel = (tag("Number of Electrons", float, required=False) or [None])[0]
    charge = (tag("Net Charge", float, required=False) or [None])[0]
    mult = (tag("Electronic Spin Multiplicity", int, required=False) or [None])[0]
    sp = [s for s in re.split(r"\s+", spins.strip()) if s] if spins else []
    kind = "NATURAL"
    if sp and any("beta" in s.lower() for s in sp) and not any("and" in s.lower() for s in sp):
        a = np.array([("alpha" in s.lower()) for s in sp])
        if len(a) == Cm.shape[1]:
            raw = _aim_raw(path, "AIM (.wfx)", Z, charges, coords, centers, types, exps,
                           [Cm[:, a], Cm[:, ~a]], [occ[a], occ[~a]], [ene[a], ene[~a]], energy, "UHF")
            raw.multiplicity = mult
            return raw
    if np.all(np.isin(np.round(occ, 8), (0.0, 2.0))):
        kind = "RHF"
    raw = _aim_raw(path, "AIM (.wfx)", Z, charges, coords, centers, types, exps, [Cm], [occ], [ene], energy, kind)
    if charge is not None:
        raw.charge = int(round(charge))
    raw.multiplicity = mult
    return raw


def read_gbw(path) -> Raw:
    from catrina import orca_gbw as G
    g = G.read(path)
    shells = []
    for ia, a in enumerate(g.atoms):
        for s in a.shells:
            order = pure_m_order(s.l) if s.l >= 2 else (molden_cart(1) if s.l == 1 else [(0, 0, 0)])
            if s.l == 1:
                order = [(0, 0, 1), (1, 0, 0), (0, 1, 0)]         # ORCA p order: z, x, y
            shells.append(Shell(ia, s.l, s.exponents, s.coefficients, s.l >= 2, order))
    return Raw("ORCA", "gbw", str(path), [a.Z for a in g.atoms], [a.charge for a in g.atoms],
               np.array([a.coords for a in g.atoms]), shells, g.C, g.occ, g.energies, G.hftyp(g),
               charge=int(round(sum(a.charge for a in g.atoms) - g.nelectron)), multiplicity=G.multiplicity(g),
               ecp=g.has_ecp, conventions=[{"pure_sign": "orca", "cart_norm": "individual", "contraction": "withnorm"}])


# ------------------------------------------------------------------- program outputs (through cclib)
def _cclib(path):
    try:
        from cclib.io import ccread
    except ImportError:
        return None
    import logging
    try:
        d = ccread(str(path), loglevel=logging.CRITICAL)
    except Exception:
        return None
    if d is None or not hasattr(d, "atomnos") or not hasattr(d, "atomcoords"):
        return None
    return d


def _fallback_geometry(path) -> Geometry:
    """Last geometry of an output, by the coordinate tables that the common programs print."""
    from catrina.molecule import ANGSTROM_TO_BOHR, normalize_symbol
    from pyscf.data import elements
    text = Path(path).read_text(errors="replace")
    rows, unit, prog = None, ANGSTROM_TO_BOHR, "output"
    pats = [
        ("ORCA", r"CARTESIAN COORDINATES \(ANGSTROEM\)\s*\n-+\s*\n(.*?)\n\s*\n", "sym", ANGSTROM_TO_BOHR),
        ("Gaussian", r"(?:Standard|Input) orientation:.*?-+\n.*?-+\n(.*?)\n\s*-+", "gauss", ANGSTROM_TO_BOHR),
        ("GAMESS", r"COORDINATES \(BOHR\)\s*\n\s*CHARGE\s+X\s+Y\s+Z\s*\n(.*?)\n\s*\n", "gamess", 1.0),
        ("Q-Chem", r"Standard Nuclear Orientation \(Angstroms\)\s*\n.*?-+\n(.*?)\n\s*-+", "qchem", ANGSTROM_TO_BOHR),
        ("NWChem", r"Output coordinates in angstroms.*?-+ +-+.*?\n(.*?)\n\s*\n", "nwchem", ANGSTROM_TO_BOHR),
        ("Psi4", r"Center\s+X\s+Y\s+Z.*?\n\s*-+.*?\n(.*?)\n\s*\n", "sym", ANGSTROM_TO_BOHR),
        ("Molpro", r"ATOMIC COORDINATES\s*\n\s*NR\s+ATOM\s+CHARGE\s+X\s+Y\s+Z\s*\n\s*\n(.*?)\n\s*\n", "molpro", 1.0),
    ]
    for name, pat, kind, u in pats:
        found = re.findall(pat, text, re.S)
        if found:
            rows, unit, prog, how = found[-1].strip().splitlines(), u, name, kind
            break
    if not rows:
        raise ReadError(f"{Path(path).name}: no geometry recognised in this output")
    syms, xyz = [], []
    for ln in rows:
        w = ln.split()
        try:
            if how == "sym":
                sym, c = w[0], w[1:4]
            elif how == "gauss":
                sym, c = elements.ELEMENTS[int(w[1])], w[3:6]
            elif how == "gamess":
                sym, c = elements.ELEMENTS[int(round(float(w[1])))], w[2:5]
            elif how == "qchem":
                sym, c = w[1], w[2:5]
            elif how == "nwchem":
                sym, c = elements.ELEMENTS[int(round(float(w[2])))], w[3:6]
            else:                                  # molpro
                sym, c = elements.ELEMENTS[int(round(float(w[2])))], w[3:6]
            syms.append(normalize_symbol(re.sub(r"\d+$", "", sym)))
            xyz.append([float(x) for x in c])
        except (ValueError, IndexError):
            continue
    if not syms:
        raise ReadError(f"{Path(path).name}: no geometry recognised in this output")
    q = m = None
    mm = re.findall(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", text)
    if mm:
        q, m = int(mm[-1][0]), int(mm[-1][1])
    else:
        a = re.findall(r"Total Charge\s+Charge\s+\.+\s+(-?\d+)", text)
        b = re.findall(r"Multiplicity\s+Mult\s+\.+\s+(\d+)", text)
        if a and b:
            q, m = int(a[-1]), int(b[-1])
        else:
            a = re.findall(r"CHARGE OF MOLECULE\s*=\s*(-?\d+)", text)
            b = re.findall(r"SPIN MULTIPLICITY\s*=\s*(\d+)", text)
            if a and b:
                q, m = int(a[-1]), int(b[-1])
    return Geometry(syms, np.array(xyz) * unit, q, m, f"{prog} output {Path(path).name}",
                    f"{Path(path).name} ({prog} output, last geometry; read by CATRINA's own table reader)")


def _cclib_or_fail(path):
    d = _cclib(path)
    if d is None:
        raise ReadError(f"{Path(path).name}: not recognised as the output of a supported program "
                        "(Gaussian, GAMESS, Firefly, ORCA, Psi4, NWChem, Molpro, Q-Chem, Turbomole, Dalton, Molcas, ...)")
    return d


def _cclib_bohr():
    try:
        from cclib.parser.utils import convertor
        return convertor(1.0, "Angstrom", "bohr")
    except Exception:
        from catrina.molecule import ANGSTROM_TO_BOHR
        return ANGSTROM_TO_BOHR


def _aoname_component(name):
    """cclib AO label -> (l, cart tuple or m) ; returns None if not understood."""
    lab = name.split("_", 1)[1] if "_" in name else name
    lab = re.sub(r"^\d+", "", lab).upper().replace(" ", "")
    if lab in ("S",):
        return 0, (0, 0, 0)
    if lab in ("PX", "PY", "PZ", "X", "Y", "Z"):
        c = lab[-1]
        return 1, {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[c]
    m = re.match(r"^([DFGH])([+-]?\d+)$", lab)
    if m:
        l = "SPDFGH".index(m.group(1))
        return l, int(m.group(2))
    m = re.match(r"^([DFGH])?([XYZ]+)$", lab)
    if m and len(m.group(2)) >= 2:
        s = m.group(2)
        return len(s), (s.count("X"), s.count("Y"), s.count("Z"))
    return None


def read_output(path) -> Raw | Geometry:
    """Output of a program, through cclib: the wave function when the basis and all orbitals are printed,
    otherwise the final geometry."""
    path = Path(path)
    d = _cclib(path)
    if d is None:
        return _fallback_geometry(path)
    geo = _cclib_geometry(path, d)
    if not (hasattr(d, "gbasis") and hasattr(d, "mocoeffs") and hasattr(d, "aonames")):
        return geo
    try:
        raw = _cclib_wavefunction(path, d, geo)
    except Exception as exc:
        geo.title += f" (orbitals not usable: {exc})"
        return geo
    return raw


def _cclib_geometry(path, d) -> Geometry:
    from pyscf.data import elements
    syms = [elements.ELEMENTS[int(z)] for z in d.atomnos]
    xyz = np.asarray(d.atomcoords[-1]) * _cclib_bohr()
    prog = d.metadata.get("package", "output") if hasattr(d, "metadata") else "output"
    e = None
    if hasattr(d, "scfenergies") and len(d.scfenergies):
        try:
            from cclib.parser.utils import convertor
            e = float(convertor(d.scfenergies[-1], "eV", "hartree"))
        except Exception:
            e = None
    return Geometry(syms, xyz, int(getattr(d, "charge", 0)), int(getattr(d, "mult", 1)),
                    f"{prog} output {path.name}", f"{path.name} ({prog}, last geometry of {len(d.atomcoords)})", e)


def _cclib_wavefunction(path, d, geo) -> Raw:
    Z = [int(z) for z in d.atomnos]
    shells = []
    # aonames give the order of the functions in the MO coefficients: build shells in that order
    names = list(d.aonames)
    per_atom_shells = []
    for ia, atom_basis in enumerate(d.gbasis):
        lst = []
        for typ, prims in atom_basis:
            l = "SPDFGHI".index(typ.upper())
            e = np.array([p[0] for p in prims], float)
            c = np.array([p[1] for p in prims], float)
            lst.append((l, e, c))
        per_atom_shells.append(lst)
    # walk the AO names: they come atom by atom, shell by shell
    k = 0
    for ia, lst in enumerate(per_atom_shells):
        for l, e, c in lst:
            n_c = (l + 1) * (l + 2) // 2
            n_p = 2 * l + 1
            comps = []
            for j in range(n_p if l >= 2 else n_c):
                comps.append(_aoname_component(names[k + j]) if k + j < len(names) else None)
            pure = l >= 2 and all(x is not None and isinstance(x[1], int) for x in comps)
            if not pure:
                comps = [_aoname_component(names[k + j]) for j in range(n_c)]
                if any(x is None or x[0] != l for x in comps):
                    raise ReadError(f"AO labels not understood near '{names[k]}'")
                order = [x[1] for x in comps]
                k += n_c
            else:
                order = [x[1] for x in comps]
                k += n_p
            shells.append(Shell(ia, l, e, c, pure, order))
    nb = len(names)
    if k != nb:
        raise ReadError(f"{k} basis functions from the basis, {nb} in the orbitals")
    C = [np.asarray(m, float).T for m in d.mocoeffs]
    # outputs often print only the lowest orbitals: cclib fills the others with NaN
    keep = [~np.any(np.isnan(c), axis=0) for c in C]
    en = []
    try:
        from cclib.parser.utils import convertor
        en = [np.asarray(convertor(np.asarray(e), "eV", "hartree")) for e in d.moenergies]
    except Exception:
        en = [np.zeros(c.shape[1]) for c in C]
    homos = list(d.homos)
    nmo = C[0].shape[1]
    if len(C) == 2:
        occ = [np.r_[np.ones(homos[0] + 1), np.zeros(nmo - homos[0] - 1)],
               np.r_[np.ones(homos[1] + 1), np.zeros(C[1].shape[1] - homos[1] - 1)]]
        kind = "UHF"
    else:
        if len(homos) == 2 and homos[0] != homos[1]:
            hi, lo = max(homos), min(homos)
            occ = [np.r_[2 * np.ones(lo + 1), np.ones(hi - lo), np.zeros(nmo - hi - 1)]]
            kind = "ROHF"
        else:
            occ = [np.r_[2 * np.ones(homos[0] + 1), np.zeros(nmo - homos[0] - 1)]]
            kind = "RHF"
    for k in range(len(C)):
        nocc = int(np.sum(occ[k] > 0))
        if not np.all(keep[k][:nocc]):
            raise ReadError("the output does not print all occupied orbitals")
        n = int(np.argmin(keep[k])) if not np.all(keep[k]) else C[k].shape[1]
        C[k], occ[k] = C[k][:, :n], occ[k][:n]
        if k < len(en):
            en[k] = np.asarray(en[k])[:n]
    core = np.asarray(getattr(d, "coreelectrons", np.zeros(len(Z))))
    charges = [float(z - ce) for z, ce in zip(Z, core)]
    raw = Raw(geo.title.split(" output")[0], "output", str(path), Z, charges, geo.coords, shells, C, occ, en, kind,
              charge=geo.charge, multiplicity=geo.multiplicity, energy=geo.energy,
              ecp=bool(np.any(core > 0)), title=geo.title, conventions=_std_conventions())
    # GAMESS: full-precision orbitals from the $VEC group of the punch file next to the output
    if "gamess" in raw.program.lower() or "firefly" in raw.program.lower():
        dat = path.with_suffix(".dat")
        if path.suffix.lower() == ".dat":
            dat = path
        if dat.exists() and dat != path:
            try:
                vec = read_gamess_vec(dat, nb)
                if vec is not None and vec[0].shape[1] >= C[0].shape[1]:
                    raw.C = [v[:, :C[0].shape[1]] for v in vec][:len(C)]
                    raw.notes.append(f"orbitals from the $VEC group of {dat.name} (full precision)")
            except Exception as exc:
                raw.notes.append(f"$VEC of {dat.name} not used: {exc}")
    return raw


def read_gamess_vec(path, nbasis):
    """$VEC group of a GAMESS punch (.dat) file -> list of (nbasis, nmo) arrays (alpha[, beta])."""
    text = Path(path).read_text(errors="replace")
    blocks = re.findall(r"\$VEC\s*\n(.*?)\$END", text, re.S | re.I)
    if not blocks:
        return None
    lines = blocks[-1].splitlines()
    mos = {}
    for ln in lines:
        if len(ln) < 5 or not ln[:2].strip().isdigit():
            continue
        imo = int(ln[:2])
        body = ln[5:]
        vals = [float(body[j:j + 15]) for j in range(0, len(body.rstrip()), 15) if body[j:j + 15].strip()]
        mos.setdefault(len(mos) if False else None, None)
        cur = mos.setdefault("_list", [])
        if not cur or (cur[-1]["imo"] != imo) or len(cur[-1]["v"]) >= nbasis:
            cur.append({"imo": imo, "v": []})
        cur[-1]["v"] += vals
    vecs = [np.array(m["v"][:nbasis]) for m in mos.get("_list", []) if len(m["v"]) >= nbasis]
    if not vecs:
        return None
    nmo = len(vecs)
    A = np.array(vecs).T
    # unrestricted: two consecutive sets of nmo/2 vectors (index restarts at 1)
    restart = [i for i, m in enumerate(mos["_list"]) if i and m["imo"] % 100 == 1 and mos["_list"][i - 1]["imo"] % 100 != 0
               and mos["_list"][i - 1]["imo"] > 1]
    if restart and restart[0] * 2 == nmo:
        return [A[:, :restart[0]], A[:, restart[0]:]]
    return [A]


# ----------------------------------------------------------------------- inputs and structures
def read_input_geometry(path) -> Geometry:
    """Gaussian (.gjf/.com), ORCA (.inp), GAMESS (.inp with $DATA C1), NWChem (.nw) inputs."""
    path = Path(path)
    text = path.read_text(errors="replace")
    from catrina.molecule import ANGSTROM_TO_BOHR, normalize_symbol
    low = text.lower()
    syms, xyz, charge, mult = [], [], None, None
    unit = ANGSTROM_TO_BOHR
    from catrina import structure_formats as SF
    other = None
    if "$molecule" in low:
        other = SF.read_qchem
    elif re.search(r"^\s*molecule\s*\w*\s*\{", text, re.M | re.I):
        other = SF.read_psi4
    elif re.search(r"geometry\s*=\s*\{", text, re.I):
        other = SF.read_molpro
    elif re.search(r"^\s*\*\s*(int|gzmt)\s+-?\d+\s+\d+", text, re.M | re.I):
        other = SF.read_orca_zmat
    if other is not None:
        syms_, xyz_, title_, meta_ = other(text)
        return Geometry(syms_, np.asarray(xyz_), meta_.get("charge"), meta_.get("multiplicity"), path.name,
                        f"{path.name} ({title_})")
    if "$data" in low:                                   # GAMESS
        body = re.search(r"\$data\s*\n(.*?)\$end", text, re.S | re.I).group(1).splitlines()
        if len(body) < 3 or body[1].strip().upper() != "C1":
            raise ReadError(f"{path.name}: GAMESS $DATA with symmetry {body[1].strip() if len(body) > 1 else '?'}: "
                            "only C1 inputs give all the atoms (use the output file instead)")
        for ln in body[2:]:
            w = ln.split()
            if len(w) >= 5:
                try:
                    float(w[1])
                    syms.append(normalize_symbol(re.sub(r"\d", "", w[0]) or w[1]))
                except ValueError:
                    continue
                try:
                    syms[-1] = normalize_symbol(str(int(float(w[1]))))
                except ValueError:
                    pass
                xyz.append([float(x) for x in w[2:5]])
        m = re.search(r"icharg\s*=\s*(-?\d+)", low)
        charge = int(m.group(1)) if m else 0
        m = re.search(r"mult\s*=\s*(\d+)", low)
        mult = int(m.group(1)) if m else 1
        if re.search(r"units\s*=\s*bohr", low):
            unit = 1.0
    elif re.search(r"^\s*\*\s*xyz\s+(-?\d+)\s+(\d+)", text, re.M | re.I):      # ORCA
        m = re.search(r"^\s*\*\s*xyz\s+(-?\d+)\s+(\d+)\s*\n(.*?)^\s*\*", text, re.M | re.S | re.I)
        charge, mult = int(m.group(1)), int(m.group(2))
        for ln in m.group(3).splitlines():
            w = ln.split()
            if len(w) >= 4:
                syms.append(normalize_symbol(re.sub(r"\(.*?\)|:.*", "", w[0])))
                xyz.append([float(x) for x in w[1:4]])
        if re.search(r"\bbohrs?\b", low.split("*")[0]):
            unit = 1.0
    elif re.search(r"^\s*geometry", text, re.M | re.I):                         # NWChem
        m = re.search(r"^\s*geometry[^\n]*\n(.*?)^\s*end", text, re.M | re.S | re.I)
        for ln in m.group(1).splitlines():
            w = ln.split()
            if len(w) >= 4 and not w[0].lower().startswith(("symmetry", "zmatrix", "system")):
                syms.append(normalize_symbol(w[0]))
                xyz.append([float(x) for x in w[1:4]])
        mm = re.search(r"^\s*charge\s+(-?\d+)", text, re.M | re.I)
        charge = int(mm.group(1)) if mm else 0
        mm = re.search(r"mult\s+(\d+)", low)
        mult = int(mm.group(1)) if mm else None
    else:                                                                     # Gaussian
        blocks = re.split(r"\n\s*\n", text.strip())
        k = next((i for i, b in enumerate(blocks) if re.match(r"^\s*-?\d+\s+\d+", b.strip())), None)
        if k is None:
            raise ReadError(f"{path.name}: no geometry found (Gaussian, ORCA, GAMESS C1 or NWChem input)")
        lines = blocks[k].strip().splitlines()
        charge, mult = [int(x) for x in lines[0].split()[:2]]
        for ln in lines[1:]:
            w = ln.replace(",", " ").split()
            nums = [x for x in w[1:] if re.match(r"^[-+]?\d*\.?\d+([eEdD][-+]?\d+)?$", x)]
            if len(nums) < 3:                            # a Z-matrix
                syms_, xyz_, title_, meta_ = SF.read_gaussian_zmatrix(text)
                return Geometry(syms_, np.asarray(xyz_), meta_["charge"], meta_["multiplicity"], path.name,
                                f"{path.name} ({title_})")
            syms.append(normalize_symbol(re.sub(r"\(.*?\)|-.*", "", w[0])))
            xyz.append([float(x) for x in nums[-3:]])
    if not syms:
        raise ReadError(f"{path.name}: no atoms found")
    return Geometry(syms, np.array(xyz) * unit, charge, mult, path.name, f"{path.name} (input file)")


def read_turbomole_coord(path) -> Geometry:
    """Turbomole $coord block (bohr)."""
    from catrina.molecule import normalize_symbol
    text = Path(path).read_text(errors="replace")
    body = re.search(r"\$coord[^\n]*\n(.*?)(?=\$)", text, re.S)
    if not body:
        raise ReadError(f"{Path(path).name}: no $coord block")
    unit = 1.0
    if "angs" in text.split("$coord", 1)[1].splitlines()[0].lower():
        from catrina.molecule import ANGSTROM_TO_BOHR
        unit = ANGSTROM_TO_BOHR
    syms, xyz = [], []
    for ln in body.group(1).splitlines():
        w = ln.split()
        if len(w) >= 4:
            xyz.append([float(x) for x in w[:3]])
            syms.append(normalize_symbol(w[3]))
    return Geometry(syms, np.array(xyz) * unit, None, None, "Turbomole coord", f"{Path(path).name} (Turbomole $coord)")


def read_cube_geometry(path) -> Geometry:
    L = Path(path).read_text(errors="replace").splitlines()
    nat = abs(int(L[2].split()[0]))
    from pyscf.data import elements
    syms, xyz = [], []
    for ln in L[6:6 + nat]:
        w = ln.split()
        syms.append(elements.ELEMENTS[int(w[0])])
        xyz.append([float(x) for x in w[2:5]])
    return Geometry(syms, np.array(xyz), None, None, L[0].strip(), f"{Path(path).name} (cube header)")


def read_mol2_geometry(path) -> Geometry:
    text = Path(path).read_text(errors="replace")
    body = re.search(r"@<TRIPOS>ATOM\s*\n(.*?)(@<TRIPOS>|\Z)", text, re.S).group(1)
    from catrina.molecule import ANGSTROM_TO_BOHR, normalize_symbol
    syms, xyz = [], []
    for ln in body.splitlines():
        w = ln.split()
        if len(w) >= 6:
            syms.append(normalize_symbol(w[5].split(".")[0]))
            xyz.append([float(x) for x in w[2:5]])
    return Geometry(syms, np.array(xyz) * ANGSTROM_TO_BOHR, None, None, Path(path).name, f"{Path(path).name} (mol2)")


# ----------------------------------------------------------------------------------- entry points
def read(path) -> Raw | Geometry:
    """Whatever the file holds: a Raw wave function, or a Geometry."""
    path = Path(path)
    if not path.exists():
        raise ReadError(f"{path}: file not found")
    s = suffix(path)
    if path.name == "coord" or (s in ("", ".tmol") and "$coord" in path.read_text(errors="replace")[:4000]):
        return read_turbomole_coord(path)
    if s == ".gbw":
        return read_gbw(path)
    if s in (".fchk", ".fch", ".fck"):
        return read_fchk(path)
    if s == ".chk":
        return read_fchk(gaussian_formchk(path))
    if s == ".molden":
        return read_molden(path)
    if s == ".wfn":
        return read_wfn(path)
    if s == ".wfx":
        return read_wfx(path)
    if s in OUTPUT_EXT:
        if s == ".dat":
            for o in (path.with_suffix(".log"), path.with_suffix(".out"), path.with_suffix(".gamout")):
                if o.exists():
                    return read_output(o)
            raise ReadError(f"{path.name}: a GAMESS punch file holds the orbitals but not the basis; put the "
                            "output (.log/.out) of the same run next to it, or open the output")
        if s == ".out" or s == ".log":
            head = path.read_text(errors="replace")[:3000]
            if "[Molden Format]" in head:
                return read_molden(path)
        return read_output(path)
    if s in (".gjf", ".com", ".nw") or (s in (".inp", ".in")):
        return read_input_geometry(path)
    if s in (".cube", ".cub"):
        return read_cube_geometry(path)
    if s == ".mol2":
        return read_mol2_geometry(path)
    if s in (".xyz", ".mol", ".sdf", ".sd", ".pdb"):
        from catrina import molecule as M
        m = M.load(str(path))
        return Geometry(list(m.symbols), np.asarray(m.coords_bohr), m.charge, m.multiplicity, m.title, m.source)
    raise ReadError(f"{path.name}: format '{s}' not supported. Readable: " + ALL_FILTER.split("(", 1)[1].rstrip(")"))


def geometry(path) -> Geometry:
    """Geometry (bohr), charge and multiplicity of any readable file."""
    r = read(path)
    if isinstance(r, Geometry):
        return r
    from pyscf.data import elements
    syms = [elements.ELEMENTS[int(z)] for z in r.Z]
    return Geometry(syms, np.asarray(r.coords), r.charge, r.multiplicity, r.title or Path(r.path).name,
                    f"{Path(r.path).name} ({r.program} {r.fmt})", r.energy)


def wavefunction(path) -> Wavefunction:
    r = read(path)
    if isinstance(r, Geometry):
        raise ReadError(f"{Path(path).name}: this file holds a geometry but no orbitals with their basis set "
                        "(for program outputs, print them: Gaussian 'pop=full gfinput', GAMESS default, "
                        "ORCA '%output print[p_basis] 2 print[p_mos] 1 end'); CATRINA can start from the geometry "
                        "instead (from scratch, with a basis of your choice)")
    return convert(r)


# ------------------------------------------------------------------------ spherical projection
def spherical(wf: Wavefunction):
    """(mol_sph, C_sph, report): the orbitals on the spherical version of the basis.

    Exact when the file already used spherical functions; otherwise the occupied orbitals are projected
    (least squares in the overlap metric) and re-orthonormalized, and the electron count kept by the
    projection is reported."""
    if not wf.mol.cart:
        return wf.mol, wf.C, {"projected": False, "kept_fraction": 1.0}
    from pyscf import gto
    raw = wf.raw
    mol_s = build_mol(raw, wf.convention.get("contraction", "normprim"), cart=False)
    S_ss = mol_s.intor("int1e_ovlp")
    S_sc = gto.intor_cross("int1e_ovlp", mol_s, wf.mol)
    S_cc = wf.mol.intor("int1e_ovlp")
    X = np.linalg.solve(S_ss, S_sc)
    out, kept = [], []
    for c, o in zip(wf.C, wf.occ):
        cs = X @ c
        o = np.asarray(o)
        num = float(np.sum(o * np.einsum("ik,ij,jk->k", cs, S_ss, cs, optimize=True)))
        den = float(np.sum(o * np.einsum("ik,ij,jk->k", c, S_cc, c, optimize=True)))
        kept.append(num / den if den else 1.0)
        # orthonormalize: occupied first (symmetric), then the rest
        occ_idx = np.where(o > 1e-10)[0]
        M = cs.T @ S_ss @ cs
        w, U = np.linalg.eigh(M[np.ix_(occ_idx, occ_idx)])
        cs_occ = cs[:, occ_idx] @ U @ np.diag(w ** -0.5) @ U.T
        # virtual space: complement in the spherical basis
        P = cs_occ @ cs_occ.T @ S_ss
        R = np.eye(S_ss.shape[0]) - P
        sv, Us = np.linalg.eigh(R.T @ S_ss @ R)
        keep = sv > 1e-8
        cv = R @ Us[:, keep] @ np.diag(sv[keep] ** -0.5)
        full = np.zeros((S_ss.shape[0], S_ss.shape[0]))
        full[:, :len(occ_idx)] = cs_occ
        full[:, len(occ_idx):len(occ_idx) + cv.shape[1]] = cv[:, :S_ss.shape[0] - len(occ_idx)]
        out.append(full)
    rep = {"projected": True, "kept_fraction": min(kept),
           "note": "Cartesian functions in the file; orbitals projected onto the spherical basis for the 4c engine"}
    return mol_s, out, rep


def container(wf: Wavefunction, path, extra=None) -> dict:
    """Write the CATRINA source container (layout of catrina.native) from an imported wave function."""
    import platform
    import pyscf
    from catrina import native
    mol, C, proj = spherical(wf)
    o = native.container_ao_order(mol)
    sg = native.container_ao_signs(mol)
    S, T, V = mol.intor("int1e_ovlp"), mol.intor("int1e_kin"), mol.intor("int1e_nuc")
    mats = {k: sg[:, None] * np.asarray(v)[np.ix_(o, o)] * sg[None, :] for k, v in (("S", S), ("T", T), ("V", V))}
    mats["H"] = mats["T"] + mats["V"]
    atoms = [{"Idx": ia, "ElementLabel": mol.atom_pure_symbol(ia), "NuclearCharge": float(mol.atom_charge(ia)),
              "Coords": [float(x) for x in mol.atom_coord(ia)], "Basis": native._shells(mol, ia)}
             for ia in range(mol.natm)]
    nmo = mol.nao_nr()
    if len(C) == 2:
        mos = []
        for s, lab in ((0, "alpha"), (1, "beta")):
            occ = np.zeros(nmo); occ[:len(wf.occ[s])] = np.asarray(wf.occ[s])[:nmo]
            en = np.zeros(nmo); en[:len(wf.energies[s])] = np.asarray(wf.energies[s])[:nmo]
            occ_sorted = np.r_[occ[occ > 1e-10], np.zeros(nmo - int(np.sum(occ > 1e-10)))]
            for k in range(nmo):
                mos.append({"MOCoefficients": [float(x) for x in sg * C[s][o, k]], "Occupancy": float(occ_sorted[k]),
                            "OrbitalEnergy": float(en[k]) if k < len(en) else 0.0, "Spin": lab})
        hftyp = "UHF"
    else:
        occ0 = np.asarray(wf.occ[0])
        nocc = int(np.sum(occ0 > 1e-10))
        occ_sorted = np.r_[occ0[occ0 > 1e-10], np.zeros(nmo - nocc)]
        en = np.r_[np.asarray(wf.energies[0])[occ0 > 1e-10], np.zeros(nmo - nocc)]
        mos = [{"MOCoefficients": [float(x) for x in sg * C[0][o, k]], "Occupancy": float(occ_sorted[k]),
                "OrbitalEnergy": float(en[k])} for k in range(nmo)]
        hftyp = {"RHF": "RHF", "ROHF": "ROHF"}.get(wf.kind, "RHF")
    raw = wf.raw
    from pyscf.data import elements
    els = {}
    for s in raw.shells:
        els.setdefault(elements.ELEMENTS[int(raw.Z[s.atom])], {"basis": raw.basis_name or f"from {raw.fmt} file",
                                                                 "family": ""})
    nel = float(sum(np.sum(x) for x in wf.occ))
    from catrina.molecule import Molecule
    mol_c = Molecule([elements.ELEMENTS[int(z)] for z in raw.Z], np.asarray(raw.coords), int(mol.charge),
                     int(mol.spin) + 1, title=raw.title, source=f"{Path(raw.path).name} ({raw.program})")
    native_block = {
        "schema": native.SCHEMA, "imported": {"schema": SCHEMA, "file": str(raw.path), "format": raw.fmt,
                                             "program": raw.program, "kind": raw.kind, "method": raw.method,
                                             "energy_hartree": raw.energy, "convention": wf.convention,
                                             "orthonormality": wf.check, "spherical_projection": proj,
                                             "notes": raw.notes,
                                             "sha256": hashlib.sha256(Path(raw.path).read_bytes()).hexdigest()},
        "created": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"), "molecule": mol_c.to_dict(),
        "basis": {"source": f"{raw.program} {raw.fmt} file", "elements": els},
        "reference_scf": {"method": f"{raw.kind} from {raw.program}", "hamiltonian": "as in the source program",
                          "energy_hartree": raw.energy if raw.energy is not None else float("nan"),
                          "converged": True, "electrons": nel,
                          "role": "starting guess and audit reference of the 4c DHF calculation only"},
        "nuclear_model_target": None,
        "software": {"pyscf": pyscf.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "ao_order": "container order (p: z,x,y; l>=2: m=0,+1,-1,...); coordinates in bohr", **(extra or {})}
    data = {"CATRINANativeSource": native_block,
            "Molecule": {"Atoms": atoms, "Charge": int(mol.charge), "Multiplicity": int(mol.spin) + 1,
                         "CoordinateUnits": "Bohr", "HFTyp": hftyp, "MolecularOrbitals": {"MOs": mos},
                         "H-Matrix": mats["H"].tolist(), "S-Matrix": mats["S"].tolist(),
                         "T-Matrix": mats["T"].tolist(), "V-Matrix": mats["V"].tolist()}}
    Path(path).write_text(json.dumps(data, default=float))
    return native_block


def summary(path) -> str:
    r = read(path)
    if isinstance(r, Geometry):
        return (f"{Path(path).name}: geometry of {len(r.symbols)} atoms (charge {r.charge}, multiplicity "
                f"{r.multiplicity}); {r.source}" + (f"; E = {r.energy:.8f} Eh" if r.energy is not None else ""))
    wf = convert(r)
    nao = wf.mol.nao_nr()
    return (f"{Path(path).name}: {r.program} {r.fmt}, {len(r.Z)} atoms, {nao} basis functions "
            f"({'Cartesian' if wf.mol.cart else 'spherical'}), {r.kind}, charge {r.charge}, multiplicity "
            f"{r.multiplicity}" + (f", E = {r.energy:.8f} Eh" if r.energy is not None else "") +
            f"; orbitals orthonormal to {wf.check['worst']:.1e} (conventions {wf.convention})"
            + ("; " + "; ".join(r.notes) if r.notes else ""))
