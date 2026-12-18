"""Coordinate formats beyond XYZ/MOL/SDF/PDB: native readers, plus ASE and Open Babel as fallbacks.

Every reader returns (symbols, coordinates in bohr, title, meta) with meta holding the charge and multiplicity
when the file states them. Native readers (no external program):

  Z-matrix        .zmat .zmt .gzmt .gzmat (Gaussian/ORCA/Molpro style, variables by name, dummy atoms X/Xx,
                  atom references by number or label); also Z-matrices inside Gaussian inputs, ORCA *int/*gzmt
                  blocks, Psi4 molecule{} and Q-Chem $molecule
  MOPAC           .mop .mopin .arc-less MOPAC Cartesian or internal input (with optimization flags)
  VASP            POSCAR, CONTCAR, .vasp, .poscar (direct or Cartesian, selective dynamics, scale factor)
  DFTB+           .gen (C, S, F)
  FHI-aims        geometry.in, .in with atom/atom_frac lines
  Quantum ESPRESSO .pwi, .qe (ATOMIC_POSITIONS angstrom/bohr/alat/crystal, CELL_PARAMETERS, celldm(1))
  CASTEP          .cell (POSITIONS_ABS / POSITIONS_FRAC, LATTICE_CART / LATTICE_ABC)
  CIF / mmCIF     .cif .mmcif (Cartesian _atom_site.Cartn_* or fractional with the cell; the asymmetric unit,
                  no symmetry expansion)
  SHELX           .res .ins (CELL and fractional atoms)
  XCrySDen        .xsf .axsf (ATOMS or PRIMCOORD; last frame)
  GROMACS         .gro (nm)
  CHARMM          .crd (CARD format)
  Materials Studio .car .arc (last frame)
  HyperChem       .hin
  CML             .cml (atomArray: x3/y3/z3 or xyz3)
  Q-Chem          .qcin ($molecule)
  Psi4            .psi4 .psi (molecule { ... }, units)
  Molpro          .mpro .molpro (geometry={...})
  Turbomole       coord (bohr) — in catrina.wavefunction_io
  multi-frame XYZ "traj.xyz@N" (frame N, 1-based; @-1 the last) and extended XYZ (comment line ignored)
  PQR, ENT        as PDB

Fallbacks for anything else: ASE (ase.io.read, about 80 formats) and Open Babel (about 110 formats), when
installed. A format can be forced with a prefix: 'zmat:file.txt', 'poscar:file', 'ase:file.extxyz',
'obabel:file.ml2'.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from catrina.molecule import ANGSTROM_TO_BOHR, normalize_symbol

NM_TO_BOHR = 10.0 * ANGSTROM_TO_BOHR
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?"


def _f(x):
    return float(str(x).replace("D", "E").replace("d", "e"))


def _sym(label):
    """Element symbol from an atom label ('C12', 'Pb1', 'H_a', 'CA' in PDB-like files is left to the caller)."""
    s = re.sub(r"[^A-Za-z]", "", str(label).split("_")[0].split("(")[0])
    if not s:
        return normalize_symbol(str(label))
    for k in (2, 1):
        try:
            return normalize_symbol(s[:k])
        except ValueError:
            continue
    return normalize_symbol(s)


def _cell_from_abc(a, b, c, alpha, beta, gamma):
    al, be, ga = (math.radians(x) for x in (alpha, beta, gamma))
    v1 = np.array([a, 0.0, 0.0])
    v2 = np.array([b * math.cos(ga), b * math.sin(ga), 0.0])
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([v1, v2, [cx, cy, cz]])


# ------------------------------------------------------------------------------------------ Z-matrix
def _zmat_value(tok, var):
    tok = tok.strip()
    neg = tok.startswith("-") and not re.fullmatch(_NUM, tok)
    name = tok[1:] if neg else tok
    if re.fullmatch(_NUM, name):
        v = _f(name)
    elif name in var:
        v = var[name]
    elif name.lower() in var:
        v = var[name.lower()]
    else:
        raise ValueError(f"Z-matrix: undefined variable '{name}'")
    return -v if neg else v


def _place(a, b, c, r, theta, phi):
    """Position of an atom at distance r from a, angle theta (deg) a-?-b ... standard NeRF."""
    th, ph = math.radians(theta), math.radians(phi)
    bc = a - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - c, bc)
    nn = np.linalg.norm(n)
    if nn < 1e-10:                                   # collinear reference: any perpendicular
        trial = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(trial, bc)
        nn = np.linalg.norm(n)
    n /= nn
    m = np.cross(n, bc)
    d2 = np.array([-r * math.cos(th), r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph)])
    return a + d2[0] * bc + d2[1] * m + d2[2] * n


def parse_zmatrix(lines, variables=None, unit=ANGSTROM_TO_BOHR):
    """Z-matrix lines (one atom per line) and a dict of variables -> symbols (dummies removed), bohr."""
    var = dict(variables or {})
    labels, pos, syms, real = [], [], [], []

    def ref(tok):
        tok = tok.strip()
        if re.fullmatch(r"\d+", tok):
            return int(tok) - 1
        if tok in labels:
            return labels.index(tok)
        raise ValueError(f"Z-matrix: unknown reference atom '{tok}'")
    for ln in lines:
        w = ln.replace(",", " ").split()
        if not w:
            continue
        lab = w[0]
        el = re.sub(r"[^A-Za-z]", "", lab)
        dummy = el.lower() in ("x", "xx", "q", "dum", "du")
        n = len(pos)
        if n == 0:
            p = np.zeros(3)
        elif n == 1:
            r = _zmat_value(w[2], var)
            p = pos[ref(w[1])] + np.array([0.0, 0.0, r])
        elif n == 2:
            a, r = ref(w[1]), _zmat_value(w[2], var)
            b, th = ref(w[3]), _zmat_value(w[4], var)
            pa, pb = pos[a], pos[b]
            u = (pb - pa) / np.linalg.norm(pb - pa)
            perp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            perp -= perp @ u * u
            perp /= np.linalg.norm(perp)
            t = math.radians(th)
            p = pa + r * (math.cos(t) * u + math.sin(t) * perp)
        else:
            a, r = ref(w[1]), _zmat_value(w[2], var)
            b, th = ref(w[3]), _zmat_value(w[4], var)
            c, ph = ref(w[5]), _zmat_value(w[6], var)
            p = _place(pos[a], pos[b], pos[c], r, th, ph)
        labels.append(lab)
        pos.append(np.asarray(p, float))
        if not dummy:
            syms.append(_sym(lab))
            real.append(len(pos) - 1)
    return syms, np.array([pos[i] for i in real]) * unit


def _variables(lines):
    var = {}
    for ln in lines:
        s = ln.strip()
        if not s or s.lower().rstrip(":") in ("variables", "constants"):
            continue
        m = re.match(r"^([A-Za-z_][\w.]*)\s*[=\s]\s*(" + _NUM + r")", s)
        if m:
            var[m.group(1)] = _f(m.group(2))
            var[m.group(1).lower()] = _f(m.group(2))
    return var


def read_zmatrix_text(text, unit=ANGSTROM_TO_BOHR):
    """A bare Z-matrix: atom lines, then (after a blank line or 'Variables:') name = value lines."""
    lines = [ln.split("!")[0].split("#")[0].rstrip() for ln in text.splitlines()]
    atoms, rest, seen_var = [], [], False
    for ln in lines:
        s = ln.strip()
        if not s:
            if atoms:
                seen_var = True
            continue
        if s.lower().rstrip(":") in ("variables", "constants"):
            seen_var = True
            continue
        if not seen_var and not re.match(r"^[A-Za-z_][\w.]*\s*=", s):
            atoms.append(s)
        else:
            rest.append(s)
    syms, xyz = parse_zmatrix(atoms, _variables(rest), unit)
    return syms, xyz, "Z-matrix", {}


# ------------------------------------------------------------------------------------------ crystal / periodic
def read_poscar(text):
    L = [ln.rstrip() for ln in text.splitlines()]
    title = L[0].strip()
    scale = _f(L[1].split()[0])
    lat = np.array([[_f(x) for x in L[i].split()[:3]] for i in (2, 3, 4)])
    lat = lat * (abs(scale) if scale > 0 else 1.0)
    if scale < 0:                                       # negative scale = target volume
        lat *= (abs(scale) / abs(np.linalg.det(lat))) ** (1 / 3)
    i = 5
    names = L[i].split()
    if all(re.fullmatch(r"\d+", x) for x in names):        # VASP 4: symbols in the title
        counts = [int(x) for x in names]
        names = title.split()[:len(counts)]
    else:
        i += 1
        counts = [int(x) for x in L[i].split()]
    i += 1
    if L[i].strip().lower().startswith("s"):            # selective dynamics
        i += 1
    direct = L[i].strip().lower()[0] in "d"
    i += 1
    syms, xyz = [], []
    for el, n in zip(names, counts):
        for _ in range(n):
            v = np.array([_f(x) for x in L[i].split()[:3]])
            xyz.append(v @ lat if direct else v * (abs(scale) if scale > 0 else 1.0))
            syms.append(_sym(el))
            i += 1
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, title, {"cell_angstrom": lat.tolist()}


def read_gen(text):
    L = [ln.split("#")[0] for ln in text.splitlines() if ln.split("#")[0].strip()]
    n, kind = int(L[0].split()[0]), L[0].split()[1].upper()
    names = L[1].split()
    syms, xyz = [], []
    for ln in L[2:2 + n]:
        w = ln.split()
        syms.append(_sym(names[int(w[1]) - 1]))
        xyz.append([_f(x) for x in w[2:5]])
    xyz = np.array(xyz)
    if kind == "F":
        lat = np.array([[_f(x) for x in L[2 + n + k].split()[:3]] for k in (1, 2, 3)])
        xyz = xyz @ lat
    return syms, xyz * ANGSTROM_TO_BOHR, "DFTB+ gen", {}


def read_aims(text):
    syms, xyz, frac, lat = [], [], [], []
    for ln in text.splitlines():
        w = ln.split("#")[0].split()
        if not w:
            continue
        if w[0] == "atom":
            xyz.append([_f(x) for x in w[1:4]]); syms.append(_sym(w[4])); frac.append(False)
        elif w[0] == "atom_frac":
            xyz.append([_f(x) for x in w[1:4]]); syms.append(_sym(w[4])); frac.append(True)
        elif w[0] == "lattice_vector":
            lat.append([_f(x) for x in w[1:4]])
    if any(frac):
        lat = np.array(lat)
        xyz = [np.asarray(v) @ lat if f else v for v, f in zip(xyz, frac)]
    if not syms:
        raise ValueError("no atom lines (FHI-aims geometry.in)")
    return syms, np.array(xyz, float) * ANGSTROM_TO_BOHR, "FHI-aims geometry", {}


def read_qe(text):
    low = text.lower()
    celldm = re.search(r"celldm\(1\)\s*=\s*(" + _NUM + ")", low)
    alat_b = _f(celldm.group(1)) if celldm else None
    m = re.search(r"a\s*=\s*(" + _NUM + ")", low)
    alat_a = _f(m.group(1)) if (m and not celldm) else None
    alat = alat_b / ANGSTROM_TO_BOHR if alat_b else alat_a
    lat = None
    m = re.search(r"cell_parameters\s*[\{\(]?\s*(\w*)[\}\)]?\s*\n((?:.*\n){3})", text, re.I)
    if m:
        u = m.group(1).lower()
        lat = np.array([[_f(x) for x in ln.split()[:3]] for ln in m.group(2).splitlines()[:3]])
        lat *= {"bohr": 1 / ANGSTROM_TO_BOHR, "alat": alat or 1.0}.get(u, 1.0)
    m = re.search(r"atomic_positions\s*[\{\(]?\s*(\w*)[\}\)]?\s*\n(.*?)(?:\n\s*\n|\n[A-Z_]{4,}|\Z)", text, re.I | re.S)
    if not m:
        raise ValueError("no ATOMIC_POSITIONS card (Quantum ESPRESSO input)")
    unit = m.group(1).lower() or "alat"
    syms, xyz = [], []
    for ln in m.group(2).splitlines():
        w = ln.split()
        if len(w) >= 4 and re.fullmatch(_NUM, w[1]):
            syms.append(_sym(w[0])); xyz.append([_f(x) for x in w[1:4]])
    xyz = np.array(xyz)
    if unit == "bohr":
        xyz = xyz / ANGSTROM_TO_BOHR
    elif unit == "alat":
        xyz = xyz * (alat or 1.0)
    elif unit == "crystal":
        if lat is None:
            raise ValueError("crystal coordinates need CELL_PARAMETERS")
        xyz = xyz @ lat
    return syms, xyz * ANGSTROM_TO_BOHR, "Quantum ESPRESSO input", {}


def _block(text, name):
    m = re.search(r"%block\s+" + name + r"\s*\n(.*?)%endblock\s+" + name, text, re.I | re.S)
    return m.group(1).splitlines() if m else None


def read_castep_cell(text):
    lat = None
    b = _block(text, "lattice_cart")
    if b:
        rows = [ln.split() for ln in b if ln.split() and re.fullmatch(_NUM, ln.split()[0])]
        lat = np.array([[_f(x) for x in r[:3]] for r in rows[:3]])
        if any(ln.strip().lower() == "bohr" for ln in b):
            lat /= ANGSTROM_TO_BOHR
    b = _block(text, "lattice_abc")
    if b:
        rows = [[_f(x) for x in ln.split()[:3]] for ln in b if ln.split() and re.fullmatch(_NUM, ln.split()[0])]
        lat = _cell_from_abc(*rows[0], *rows[1])
    syms, xyz = [], []
    for name, frac in (("positions_abs", False), ("positions_frac", True)):
        b = _block(text, name)
        if not b:
            continue
        bohr = any(ln.strip().lower() == "bohr" for ln in b)
        for ln in b:
            w = ln.split()
            if len(w) >= 4 and re.fullmatch(_NUM, w[1]):
                v = np.array([_f(x) for x in w[1:4]])
                v = v @ lat if frac else (v / ANGSTROM_TO_BOHR if bohr else v)
                syms.append(_sym(w[0])); xyz.append(v)
    if not syms:
        raise ValueError("no POSITIONS_ABS/POSITIONS_FRAC block (CASTEP .cell)")
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, "CASTEP cell", {}


def read_cif(text):
    def num(x):
        return _f(re.sub(r"\(.*\)", "", x))
    cell = {}
    for k in ("a", "b", "c", "alpha", "beta", "gamma"):
        m = re.search(r"_cell_length_" + k + r"\s+(\S+)" if k in "abc" else r"_cell_angle_" + k + r"\s+(\S+)", text)
        if m:
            cell[k] = num(m.group(1))
    lines = text.splitlines()
    syms, xyz = [], []
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() == "loop_":
            heads, j = [], i + 1
            while j < len(lines) and lines[j].strip().startswith("_"):
                heads.append(lines[j].strip().split()[0].lower()); j += 1
            if any(h.startswith("_atom_site") for h in heads) and not any("aniso" in h for h in heads):
                col = {h: k for k, h in enumerate(heads)}
                cart = all(f"_atom_site.cartn_{a}" in col for a in "xyz") or all(f"_atom_site_cartn_{a}" in col for a in "xyz")
                while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(("_", "loop_", "#")):
                    w = lines[j].split()
                    if len(w) < len(heads):
                        j += 1
                        continue

                    def get(*names):
                        for nm in names:
                            if nm in col:
                                return w[col[nm]]
                        return None
                    el = get("_atom_site_type_symbol", "_atom_site.type_symbol") or get("_atom_site_label",
                                                                                          "_atom_site.label_atom_id")
                    if cart:
                        v = [num(get(f"_atom_site.cartn_{a}", f"_atom_site_cartn_{a}")) for a in "xyz"]
                    else:
                        f = np.array([num(get(f"_atom_site_fract_{a}", f"_atom_site.fract_{a}")) for a in "xyz"])
                        v = f @ _cell_from_abc(cell["a"], cell["b"], cell["c"], cell.get("alpha", 90),
                                               cell.get("beta", 90), cell.get("gamma", 90))
                    syms.append(_sym(el)); xyz.append(v)
                    j += 1
                if syms:
                    break
            i = j
        else:
            i += 1
    if not syms:
        raise ValueError("no _atom_site loop (CIF)")
    return syms, np.array(xyz, float) * ANGSTROM_TO_BOHR, "CIF (asymmetric unit)", {}


def read_shelx(text):
    cell = None
    sfac = []
    syms, xyz = [], []
    for ln in text.splitlines():
        w = ln.split()
        if not w:
            continue
        key = w[0].upper()
        if key == "CELL":
            cell = _cell_from_abc(*[_f(x) for x in w[2:8]])
        elif key == "SFAC":
            sfac = w[1:]
        elif key in ("TITL", "LATT", "SYMM", "UNIT", "FVAR", "ZERR", "HKLF", "END", "REM", "L.S.", "PLAN", "FMAP",
                     "WGHT", "BOND", "CONF", "LIST", "ACTA", "TEMP", "SIZE", "AFIX", "PART", "MORE", "OMIT", "DFIX",
                     "EQIV", "HTAB", "SHEL", "EXTI", "SADI", "DELU", "SIMU", "ISOR", "RIGU", "Q"):
            continue
        elif len(w) >= 5 and re.fullmatch(r"\d+", w[1]) and cell is not None and not key.startswith("Q"):
            try:
                f = np.array([_f(x) for x in w[2:5]])
            except ValueError:
                continue
            f = np.where(f > 5, f - 10, f)                     # SHELX free-variable offsets (10 + x)
            syms.append(_sym(sfac[int(w[1]) - 1] if sfac else w[0])); xyz.append(f @ cell)
    if not syms:
        raise ValueError("no atoms (SHELX .res/.ins)")
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, "SHELX", {}


def read_xsf(text):
    L = [ln.split("#")[0].strip() for ln in text.splitlines()]
    syms, xyz = [], []
    i = 0
    while i < len(L):
        key = L[i].upper().split()[0] if L[i] else ""
        if key == "ATOMS":
            syms, xyz = [], []
            i += 1
            while i < len(L) and L[i] and re.match(r"^\S+\s+" + _NUM, L[i]):
                w = L[i].split(); syms.append(_sym(w[0])); xyz.append([_f(x) for x in w[1:4]]); i += 1
            continue
        if key == "PRIMCOORD":
            n = int(L[i + 1].split()[0])
            syms = [_sym(L[i + 2 + k].split()[0]) for k in range(n)]
            xyz = [[_f(x) for x in L[i + 2 + k].split()[1:4]] for k in range(n)]
            i += 2 + n
            continue
        i += 1
    if not syms:
        raise ValueError("no ATOMS or PRIMCOORD (XSF)")
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, "XSF", {}


# ------------------------------------------------------------------------------------------ molecular formats
def read_gro(text):
    L = text.splitlines()
    n = int(L[1].split()[0])
    syms, xyz = [], []
    for ln in L[2:2 + n]:
        name = ln[10:15].strip()
        syms.append(_sym(name))
        xyz.append([_f(ln[20:28]), _f(ln[28:36]), _f(ln[36:44])])
    return syms, np.array(xyz) * NM_TO_BOHR, L[0].strip(), {}


def read_charmm_crd(text):
    L = [ln for ln in text.splitlines() if not ln.startswith("*")]
    n = int(L[0].split()[0])
    syms, xyz = [], []
    for ln in L[1:1 + n]:
        w = ln.split()
        syms.append(_sym(w[3])); xyz.append([_f(x) for x in w[4:7]])
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, "CHARMM crd", {}


def read_car(text):
    frames, cur = [], None
    for ln in text.splitlines():
        if ln.startswith("!DATE"):
            cur = ([], [])
            frames.append(cur)
            continue
        if cur is None or ln.startswith(("end", "PBC", "!", "Materials", "BIOSYM")) or not ln.strip():
            continue
        w = ln.split()
        if len(w) >= 8:
            try:
                v = [_f(x) for x in w[1:4]]
            except ValueError:
                continue
            cur[0].append(_sym(w[7])); cur[1].append(v)
    if not frames or not frames[-1][0]:
        raise ValueError("no atoms (Materials Studio .car/.arc)")
    s, x = frames[-1]
    return s, np.array(x) * ANGSTROM_TO_BOHR, "Materials Studio", {}


def read_hin(text):
    syms, xyz = [], []
    for ln in text.splitlines():
        w = ln.split()
        if w and w[0] == "atom":
            syms.append(_sym(w[3])); xyz.append([_f(x) for x in w[7:10]])
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, "HyperChem", {}


def read_cml(text):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(text)
    syms, xyz = [], []
    for el in root.iter():
        if el.tag.split("}")[-1] == "atom":
            a = el.attrib
            if "x3" in a:
                v = [_f(a["x3"]), _f(a["y3"]), _f(a["z3"])]
            elif "xyz3" in a:
                v = [_f(x) for x in a["xyz3"].split()]
            elif "xFract" in a:
                raise ValueError("CML with fractional coordinates: not supported")
            else:
                v = [_f(a.get("x2", 0)), _f(a.get("y2", 0)), 0.0]
            syms.append(_sym(a.get("elementType", a.get("id", "X"))))
            xyz.append(v)
    if not syms:
        raise ValueError("no atoms (CML)")
    meta = {}
    for el in root.iter():
        if el.tag.split("}")[-1] == "molecule" and "formalCharge" in el.attrib:
            meta["charge"] = int(el.attrib["formalCharge"])
        if el.tag.split("}")[-1] == "molecule" and "spinMultiplicity" in el.attrib:
            meta["multiplicity"] = int(el.attrib["spinMultiplicity"])
    return syms, np.array(xyz) * ANGSTROM_TO_BOHR, "CML", meta


def _cart_or_zmat(lines, unit):
    """Lines of atoms: Cartesian (Sym x y z) or Z-matrix."""
    rows = [ln.replace(",", " ").split() for ln in lines if ln.strip()]
    if rows and all(len(r) >= 4 and all(re.fullmatch(_NUM, x) for x in r[1:4]) for r in rows):
        return [_sym(r[0]) for r in rows], np.array([[_f(x) for x in r[1:4]] for r in rows]) * unit
    atoms = [ln for ln in lines if ln.strip() and not re.match(r"^\s*[A-Za-z_][\w.]*\s*=", ln)]
    var = _variables([ln for ln in lines if re.match(r"^\s*[A-Za-z_][\w.]*\s*=", ln)])
    return parse_zmatrix(atoms, var, unit)


def read_qchem(text):
    m = re.search(r"\$molecule\s*\n(.*?)\$end", text, re.S | re.I)
    if not m:
        raise ValueError("no $molecule section (Q-Chem input)")
    L = [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]
    if L[0].lower() == "read":
        raise ValueError("Q-Chem '$molecule read': the geometry is in another file")
    ch, mu = [int(x) for x in L[0].split()[:2]]
    unit = 1.0 if re.search(r"input_bohr\s*(=|\s)\s*true", text, re.I) else ANGSTROM_TO_BOHR
    syms, xyz = _cart_or_zmat(L[1:], unit)
    return syms, xyz, "Q-Chem input", {"charge": ch, "multiplicity": mu}


def read_psi4(text):
    m = re.search(r"molecule\s*\w*\s*\{(.*?)\}", text, re.S | re.I)
    if not m:
        raise ValueError("no molecule { } block (Psi4 input)")
    meta, unit, atoms = {}, ANGSTROM_TO_BOHR, []
    for ln in m.group(1).splitlines():
        s = ln.split("#")[0].strip()
        if not s or s == "--":
            continue
        low = s.lower()
        if low.startswith("units"):
            unit = 1.0 if ("bohr" in low or "au" in low.split()) else ANGSTROM_TO_BOHR
        elif low.startswith(("symmetry", "no_reorient", "no_com", "noreorient", "nocom", "pubchem")):
            continue
        elif re.fullmatch(r"-?\d+\s+\d+", s) and "charge" not in meta:
            meta["charge"], meta["multiplicity"] = [int(x) for x in s.split()]
        else:
            atoms.append(s)
    syms, xyz = _cart_or_zmat(atoms, unit)
    return syms, xyz, "Psi4 input", meta


def read_molpro(text):
    m = re.search(r"geometry\s*=\s*\{(.*?)\}", text, re.S | re.I)
    if not m:
        raise ValueError("no geometry={...} block (Molpro input)")
    body = [ln.split("!")[0].strip() for ln in m.group(1).replace(";", "\n").splitlines()]
    body = [b for b in body if b and not b.lower().startswith(("angstrom", "bohr", "noorient", "nosym", "symmetry"))]
    if body and re.fullmatch(r"\d+", body[0]):                   # xyz-style block: count, title, atoms
        body = body[2:]
    unit = 1.0 if re.search(r"\bbohr\b", m.group(1), re.I) else ANGSTROM_TO_BOHR
    var = _variables([ln for ln in text.splitlines() if re.match(r"^\s*[A-Za-z_]\w*\s*=\s*" + _NUM, ln)])
    rows = [b.replace(",", " ").split() for b in body]
    if all(len(r) >= 4 and all(re.fullmatch(_NUM, x) for x in r[1:4]) for r in rows):
        return [_sym(r[0]) for r in rows], np.array([[_f(x) for x in r[1:4]] for r in rows]) * unit, "Molpro", {}
    syms, xyz = parse_zmatrix(body, var, unit)
    return syms, xyz, "Molpro input", {}


def read_mopac(text):
    L = text.splitlines()
    # keywords line(s): a trailing '+' or '&' continues them
    k = 0
    while L[k].rstrip().endswith(("+", "&")):
        k += 1
    m = re.search(r"charge\s*=\s*(-?\d+)", " ".join(L[:k + 1]), re.I)
    meta = {"charge": int(m.group(1))} if m else {}
    rows = [ln.split() for ln in L[k + 3:] if ln.strip()]
    if not rows:
        raise ValueError("no atoms (MOPAC input)")
    # Cartesian: Sym x f y f z f ; internal: Sym r f a f d f na nb nc
    if all(len(r) >= 10 for r in rows[3:]) and len(rows) > 3:
        lines = []
        for i, r in enumerate(rows):
            na, nb, nc = (r[7], r[8], r[9]) if len(r) >= 10 else ("0", "0", "0")
            if i == 0:
                lines.append(r[0])
            elif i == 1:
                lines.append(f"{r[0]} {na if na != '0' else 1} {r[1]}")
            elif i == 2:
                lines.append(f"{r[0]} {na if na != '0' else 2} {r[1]} {nb if nb != '0' else 1} {r[3]}")
            else:
                lines.append(f"{r[0]} {na} {r[1]} {nb} {r[3]} {nc} {r[5]}")
        syms, xyz = parse_zmatrix(lines)
    else:
        syms = [_sym(r[0]) for r in rows]
        xyz = np.array([[_f(r[1]), _f(r[3]), _f(r[5])] for r in rows]) * ANGSTROM_TO_BOHR
    return syms, xyz, "MOPAC input", meta


def read_orca_zmat(text):
    """ORCA '* int c m' or '* gzmt c m' blocks."""
    m = re.search(r"^\s*\*\s*(int|gzmt)\s+(-?\d+)\s+(\d+)\s*\n(.*?)^\s*\*", text, re.M | re.S | re.I)
    if not m:
        raise ValueError("no *int/*gzmt block")
    meta = {"charge": int(m.group(2)), "multiplicity": int(m.group(3))}
    body = [ln for ln in m.group(4).splitlines() if ln.strip()]
    if m.group(1).lower() == "gzmt":
        syms, xyz = parse_zmatrix(body)
        return syms, xyz, "ORCA gzmt", meta
    lines = []                                           # *int: Sym na nb nc r a d (references 0 = none)
    for i, ln in enumerate(body):
        w = ln.split()
        na, nb, nc, r, a, d = w[1:7]
        if i == 0:
            lines.append(w[0])
        elif i == 1:
            lines.append(f"{w[0]} {na} {r}")
        elif i == 2:
            lines.append(f"{w[0]} {na} {r} {nb} {a}")
        else:
            lines.append(f"{w[0]} {na} {r} {nb} {a} {nc} {d}")
    syms, xyz = parse_zmatrix(lines)
    return syms, xyz, "ORCA int", meta


def read_gaussian_zmatrix(text):
    """Gaussian input with a Z-matrix (and optional Variables/Constants sections)."""
    blocks = re.split(r"\n\s*\n", text.strip())
    k = next(i for i, b in enumerate(blocks) if re.match(r"^\s*-?\d+\s+\d+\s*$", b.strip().splitlines()[0]))
    lines = blocks[k].strip().splitlines()
    ch, mu = [int(x) for x in lines[0].split()[:2]]
    atoms, var_lines = [], []
    in_var = False
    for ln in lines[1:]:
        s = ln.strip()
        if s.lower().rstrip(":") in ("variables", "constants"):
            in_var = True
            continue
        (var_lines if in_var else atoms).append(s)
    if k + 1 < len(blocks):
        var_lines += blocks[k + 1].splitlines()
    syms, xyz = parse_zmatrix(atoms, _variables(var_lines))
    return syms, xyz, "Gaussian Z-matrix", {"charge": ch, "multiplicity": mu}


def read_xyz_frame(text, frame):
    """Frame `frame` (1-based, negative from the end) of a multi-frame (or extended) XYZ file."""
    L = text.splitlines()
    frames, i = [], 0
    while i < len(L):
        s = L[i].strip()
        if not s:
            i += 1
            continue
        n = int(s.split()[0])
        frames.append((L[i + 1], L[i + 2:i + 2 + n]))
        i += 2 + n
    if not frames:
        raise ValueError("no frames (XYZ)")
    title, rows = frames[frame - 1 if frame > 0 else frame]
    syms = [_sym(r.split()[0]) for r in rows]
    xyz = np.array([[_f(x) for x in r.split()[1:4]] for r in rows]) * ANGSTROM_TO_BOHR
    return syms, xyz, f"{title.strip()} (frame {frame} of {len(frames)})", {}


# ------------------------------------------------------------------------------------------ fallbacks
def read_ase(path):
    try:
        import ase.io
    except ImportError as exc:
        raise ValueError("ASE is not installed (pip install ase)") from exc
    a = ase.io.read(str(path), index=-1)
    meta = {}
    try:
        meta["charge"] = int(round(sum(a.get_initial_charges())))
    except Exception:
        pass
    return [_sym(s) for s in a.get_chemical_symbols()], np.asarray(a.get_positions()) * ANGSTROM_TO_BOHR, \
        f"{Path(path).name} (ASE)", meta


def read_openbabel(path, fmt=None):
    try:
        from openbabel import pybel
    except ImportError:
        import shutil
        import subprocess
        ob = shutil.which("obabel")
        if not ob:
            raise ValueError("Open Babel is not installed (pip install openbabel-wheel, or the obabel program)")
        args = [ob] + ([f"-i{fmt}"] if fmt else []) + [str(path), "-oxyz"]
        txt = subprocess.run(args, capture_output=True, text=True, timeout=120).stdout
        from catrina.molecule import read_xyz
        s, x, t, meta = read_xyz(txt)
        return s, x, f"{Path(path).name} (Open Babel)", meta
    fmt = fmt or Path(path).suffix.lstrip(".").lower()
    mol = next(pybel.readfile(fmt, str(path)))
    syms = [normalize_symbol(str(a.atomicnum)) for a in mol.atoms]
    xyz = np.array([a.coords for a in mol.atoms]) * ANGSTROM_TO_BOHR
    return syms, xyz, f"{Path(path).name} (Open Babel)", {"charge": mol.charge, "multiplicity": mol.spin}


# ------------------------------------------------------------------------------------------ dispatch
TEXT_READERS = {
    "zmat": read_zmatrix_text, "poscar": read_poscar, "gen": read_gen, "aims": read_aims, "qe": read_qe,
    "castep": read_castep_cell, "cif": read_cif, "shelx": read_shelx, "xsf": read_xsf, "gro": read_gro,
    "crd": read_charmm_crd, "car": read_car, "hin": read_hin, "cml": read_cml, "qchem": read_qchem,
    "psi4": read_psi4, "molpro": read_molpro, "mopac": read_mopac,
}
EXTENSIONS = {
    ".zmat": "zmat", ".zmt": "zmat", ".gzmt": "zmat", ".gzmat": "zmat", ".vasp": "poscar", ".poscar": "poscar",
    ".gen": "gen", ".pwi": "qe", ".qe": "qe", ".cell": "castep", ".cif": "cif", ".mmcif": "cif", ".res": "shelx",
    ".ins": "shelx", ".xsf": "xsf", ".axsf": "xsf", ".gro": "gro", ".crd": "crd", ".car": "car", ".arc": "car",
    ".hin": "hin", ".cml": "cml", ".qcin": "qchem", ".psi4": "psi4", ".psi": "psi4", ".mpro": "molpro",
    ".molpro": "molpro", ".mop": "mopac", ".mopin": "mopac",
}
NAMES = {"poscar": "poscar", "contcar": "poscar", "geometry.in": "aims"}
FORMAT_NAMES = sorted(set(TEXT_READERS) | {"ase", "obabel", "xyz"})


def detect(path):
    """Format key of a file this module reads natively (by prefix, name, extension or content), or None."""
    p = Path(path)
    nm = p.name.lower()
    if nm in NAMES or nm.split(".")[0] in ("poscar", "contcar"):
        return NAMES.get(nm, "poscar")
    ext = p.suffix.lower()
    if ext in EXTENSIONS:
        return EXTENSIONS[ext]
    return None


def read(spec):
    """(symbols, coords_bohr, title, meta) of 'path', 'format:path' or 'traj.xyz@N'."""
    s = str(spec)
    fmt = None
    m = re.match(r"^([A-Za-z0-9_+-]+):(.+)$", s)
    if m and m.group(1).lower() in FORMAT_NAMES and not Path(s).exists():
        fmt, s = m.group(1).lower(), m.group(2)
    frame = None
    m = re.match(r"^(.*\.(?:xyz|extxyz))@(-?\d+)$", s, re.I)
    if m:
        s, frame = m.group(1), int(m.group(2))
    p = Path(s)
    if frame is not None:
        return read_xyz_frame(p.read_text(errors="replace"), frame)
    if fmt == "ase":
        return read_ase(p)
    if fmt == "obabel":
        return read_openbabel(p)
    if fmt == "xyz":
        from catrina.molecule import read_xyz
        return read_xyz(p.read_text(errors="replace"))
    fmt = fmt or detect(p)
    if fmt is None:
        raise ValueError(f"{p.name}: unknown coordinate format")
    return TEXT_READERS[fmt](p.read_text(errors="replace"))


def read_any(spec):
    """read(), then ASE, then Open Babel for formats this module does not know."""
    try:
        return read(spec)
    except ValueError as first:
        if "unknown coordinate format" not in str(first):
            raise
        errs = [str(first)]
        for fn in (read_ase, read_openbabel):
            try:
                return fn(Path(str(spec)))
            except Exception as exc:                          # noqa: BLE001 - report every route
                errs.append(f"{fn.__name__}: {exc}")
        raise ValueError("; ".join(errs))
