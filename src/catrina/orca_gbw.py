"""Native reader of ORCA .gbw files: geometry, basis set and molecular orbitals without ORCA.

CATRINA analyses an ORCA wave function from the .gbw file.  Until 1.0.0 the engine needed ORCA's
utility ``orca_2json`` to export the file; on a computer where the .gbw was copied from a cluster
(the common case) ORCA is not installed and the run stopped.  This module reads the binary file
directly and writes the same container the engine reads (the layout of an orca_2json export):

* ``Molecule.Atoms``: element, nuclear charge, coordinates (bohr, exactly as stored by ORCA) and the
  contracted basis shells of every atom, with contraction coefficients of normalized primitives and
  normalized contractions (the orca_2json convention);
* ``Molecule.MolecularOrbitals.MOs``: MO coefficients in ORCA's AO order and phase, occupations and
  orbital energies (alpha then beta for UHF), with ``HFTyp``;
* ``S/T/V/H-Matrix``: nonrelativistic one-electron matrices in ORCA's AO order and phase, computed
  with PySCF and mapped with the documented ORCA angular convention (order m = 0, +1, -1, +2, -2, ...;
  p as z, x, y; ORCA phases).  Because the orbitals come from ORCA and the overlap from PySCF, the
  orthonormality of the orbitals in this overlap is an independent check of the whole reading
  (geometry, basis, AO order, phases and normalization): ``check()`` reports it.

Binary layout (ORCA 5.0 and 6.x; verified byte for byte against orca_2json exports of ORCA 6.0):
  header: int64 offsets at 0 (internal), 8 (geometry), 16 (basis), 24 (orbitals), 32 (ECP; 0 = none)
  geometry: int32 natoms, then per atom 68 bytes: x, y, z (bohr), nuclear charge, finite-nucleus
            exponent, mass (float64 each), atomic number (int32), 4 x int32 (flags)
  basis: int32 number of basis groups (GTO, AUX, ...), then for each group int32 natoms and per atom
         int32 atom index, int32 number of shells, and per shell int32 l, int32, int32 nprim, int32,
         37 float64 exponents, 37 float64 coefficients (normalized primitives included)
  orbitals: int32 number of operators (1 restricted, 2 unrestricted), int32 dimension, then per
            operator: C (dim x dim float64, AO index slow), occupations, energies (dim float64 each),
            irreps and core flags (dim int32 each)
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "catrina-orca-gbw-native-v1"
MAXPRIM = 37

ELEMENTS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
            "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd "
            "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am "
            "Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
SHELL = "spdfghiklm"


class GBWError(ValueError):
    """The file is not an ORCA .gbw this reader understands; the message says why."""


@dataclass
class Shell:
    l: int
    exponents: np.ndarray
    coefficients: np.ndarray          # as stored by ORCA (normalized primitives included)


@dataclass
class Atom:
    Z: int
    symbol: str
    charge: float
    coords: np.ndarray                # bohr
    mass: float
    shells: list = field(default_factory=list)


@dataclass
class GBW:
    path: str
    atoms: list
    nops: int
    dim: int
    C: list                           # per operator: (dim AO x dim MO)
    occ: list
    energies: list
    has_ecp: bool
    basis_groups: int

    @property
    def nelectron(self) -> float:
        return float(sum(np.sum(o) for o in self.occ))


def _i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def read(path) -> GBW:
    """Read an ORCA .gbw file (ORCA 5.0/6.x)."""
    path = Path(path)
    b = path.read_bytes()
    if b.startswith(b"SYNTHETIC-GBW-PLACEHOLDER"):
        raise GBWError(f"{path.name}: this is a placeholder text file, not a .gbw written by ORCA")
    if len(b) < 64:
        raise GBWError(f"{path.name}: too small to be an ORCA .gbw file ({len(b)} bytes)")
    p_int, p_geo, p_bas, p_orb, p_ecp = struct.unpack_from("<5q", b, 0)
    for name, p in (("geometry", p_geo), ("basis", p_bas), ("orbitals", p_orb)):
        if not 40 <= p < len(b):
            raise GBWError(f"{path.name}: {name} offset {p} outside the file; not an ORCA 5/6 .gbw "
                           "(ORCA 4 files are not supported: convert with orca_2json or rerun with ORCA 5/6)")
    # geometry
    nat = _i32(b, p_geo)
    if not 0 < nat < 100000:
        raise GBWError(f"{path.name}: implausible number of atoms {nat}")
    atoms = []
    for i in range(nat):
        o = p_geo + 4 + 68 * i
        x, y, z, q, _rnuc, mass = struct.unpack_from("<6d", b, o)
        Z = _i32(b, o + 48)
        if not 0 <= Z < len(ELEMENTS) or not all(map(math.isfinite, (x, y, z, q, mass))):
            raise GBWError(f"{path.name}: unreadable atom record {i} (Z={Z})")
        atoms.append(Atom(Z, ELEMENTS[Z], q, np.array([x, y, z]), mass))
    # basis (first group = orbital basis)
    ngroups = _i32(b, p_bas)
    o = p_bas + 4
    if not 1 <= ngroups <= 16:
        raise GBWError(f"{path.name}: implausible number of basis groups {ngroups}")
    natb = _i32(b, o)
    o += 4
    if natb != nat:
        raise GBWError(f"{path.name}: the basis lists {natb} atoms, the geometry {nat}")
    for i in range(nat):
        idx, nsh = struct.unpack_from("<2i", b, o)
        o += 8
        if idx != i or not 0 <= nsh < 1000:
            raise GBWError(f"{path.name}: basis record of atom {i} unreadable (index {idx}, {nsh} shells)")
        for _ in range(nsh):
            l, _a, nprim, _c = struct.unpack_from("<4i", b, o)
            ex = np.frombuffer(b, "<f8", MAXPRIM, o + 16)[:nprim].copy()
            cf = np.frombuffer(b, "<f8", MAXPRIM, o + 16 + 8 * MAXPRIM)[:nprim].copy()
            o += 16 + 16 * MAXPRIM
            if not (0 <= l < len(SHELL) and 0 < nprim <= MAXPRIM and np.all(ex > 0) and np.all(np.isfinite(cf))):
                raise GBWError(f"{path.name}: unreadable shell on atom {i} (l={l}, nprim={nprim})")
            atoms[i].shells.append(Shell(l, ex, cf))
    # orbitals
    nops, dim = struct.unpack_from("<2i", b, p_orb)
    nbf = sum(2 * s.l + 1 for a in atoms for s in a.shells)
    if nops not in (1, 2) or dim != nbf:
        raise GBWError(f"{path.name}: orbital block has {nops} operators of dimension {dim}; the basis has "
                       f"{nbf} spherical functions")
    o = p_orb + 8
    need = nops * (dim * dim * 8 + 2 * dim * 8 + 2 * dim * 4)
    if o + need > len(b):
        raise GBWError(f"{path.name}: orbital block truncated (file of {len(b)} bytes)")
    Cs, occs, ens = [], [], []
    for _ in range(nops):
        Cs.append(np.frombuffer(b, "<f8", dim * dim, o).reshape(dim, dim).copy())
        o += dim * dim * 8
        occs.append(np.frombuffer(b, "<f8", dim, o).copy())
        o += dim * 8
        ens.append(np.frombuffer(b, "<f8", dim, o).copy())
        o += dim * 8 + 2 * dim * 4
    return GBW(str(path), atoms, nops, dim, Cs, occs, ens, bool(p_ecp), ngroups)


# ------------------------------------------------------------------------------------- conventions
def _prim_overlap(ex, l):
    a = np.asarray(ex, float)
    return (2.0 * np.sqrt(np.outer(a, a)) / np.add.outer(a, a)) ** (l + 1.5)


def json_coefficients(shell: Shell) -> list:
    """orca_2json convention: coefficients of normalized primitives, contracted function normalized.

    ORCA stores c_i * N_i(alpha_i) with the primitive normalization N_i ~ alpha_i^((2l+3)/4); any
    l-dependent constant in N_i drops out of the final normalization of the contraction."""
    d = shell.coefficients / shell.exponents ** ((2 * shell.l + 3) / 4.0)
    d = d / math.sqrt(float(d @ _prim_overlap(shell.exponents, shell.l) @ d))
    return [float(x) for x in d]


def pyscf_molecule(g: GBW, charge: int, spin: int):
    """PySCF Mole with exactly the basis of the .gbw (bohr, spherical, point nuclei)."""
    from pyscf import gto
    atoms, basis, counts = [], {}, {}
    for a in g.atoms:
        counts[a.symbol] = counts.get(a.symbol, 0) + 1
        lab = a.symbol if counts[a.symbol] == 1 else f"{a.symbol}^{counts[a.symbol]}"
        atoms.append((lab, tuple(a.coords)))
        basis[lab] = [[s.l] + [[float(e), c] for e, c in zip(s.exponents, json_coefficients(s))] for s in a.shells]
    mol = gto.Mole()
    mol.atom, mol.basis, mol.unit = atoms, basis, "Bohr"
    mol.charge, mol.spin, mol.cart, mol.verbose = int(charge), int(spin), False, 0
    mol.build()
    return mol


def _orca_phase_order(l: int):
    """ORCA AO order (m = 0, +1, -1, ...; p: z, x, y) as (PySCF local index, sign) pairs.

    Signs: ORCA's real solid harmonics differ from PySCF's by a factor -1 for |m| = 3 (f and
    higher) and |m| = 4 (g and higher) — the convention documented for orca_2mkl/molden files."""
    if l == 0:
        return [(0, 1.0)]
    if l == 1:
        return [(2, 1.0), (0, 1.0), (1, 1.0)]
    out = [(l, 1.0)]
    for m in range(1, l + 1):
        s = -1.0 if m in (3, 4) else 1.0
        out += [(l + m, s), (l - m, s)]
    return out


def orca_from_pyscf_matrix(mol) -> np.ndarray:
    """U with  X_orca = U^T X_pyscf U  for one-electron matrices (columns: ORCA AOs)."""
    n = mol.nao_nr()
    U = np.zeros((n, n))
    col = 0
    loc = mol.ao_loc_nr()
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        for idx, s in _orca_phase_order(l):
            U[loc[ib] + idx, col] = s
            col += 1
    return U


def hftyp(g: GBW) -> str:
    if g.nops == 2:
        return "UHF"
    occ = g.occ[0]
    return "ROHF" if np.any(np.abs(occ - 1.0) < 1e-12) else "RHF"


def multiplicity(g: GBW) -> int:
    if g.nops == 2:
        na, nb = float(np.sum(g.occ[0])), float(np.sum(g.occ[1]))
        return int(round(abs(na - nb))) + 1
    return int(np.sum(np.abs(g.occ[0] - 1.0) < 1e-12)) + 1


def to_container(g: GBW) -> dict:
    """The orca_2json-layout container the engine reads (plus a CATRINAGbwSource provenance block)."""
    nel = g.nelectron
    Zsum = sum(a.charge for a in g.atoms)
    charge = int(round(Zsum - nel))
    mult = multiplicity(g)
    mol = pyscf_molecule(g, charge, mult - 1)
    U = orca_from_pyscf_matrix(mol)
    S = U.T @ mol.intor("int1e_ovlp") @ U
    T = U.T @ mol.intor("int1e_kin") @ U
    V = U.T @ mol.intor("int1e_nuc") @ U
    atoms = []
    for i, a in enumerate(g.atoms):
        atoms.append({"Idx": i, "ElementLabel": a.symbol, "ElementNumber": a.Z, "NuclearCharge": float(a.charge),
                      "Coords": [float(x) for x in a.coords],
                      "Basis": [{"Shell": SHELL[s.l], "Exponents": [float(e) for e in s.exponents],
                                 "Coefficients": json_coefficients(s)} for s in a.shells]})
    mos = []
    for op in range(g.nops):
        for k in range(g.dim):
            rec = {"MOCoefficients": [float(x) for x in g.C[op][:, k]], "Occupancy": float(g.occ[op][k]),
                   "OrbitalEnergy": float(g.energies[op][k])}
            mos.append(rec)
    chk = check(g, S)
    src = {"schema": SCHEMA, "gbw": str(g.path), "reader": "catrina.orca_gbw (no ORCA needed)",
           "operators": g.nops, "dimension": g.dim, "electrons": nel, "charge": charge, "multiplicity": mult,
           "basis_groups": g.basis_groups, "has_ecp": g.has_ecp, "coordinates": "bohr, as stored in the .gbw",
           "one_electron_matrices": "nonrelativistic S, T, V, H from PySCF in ORCA AO order and phase",
           "check": chk}
    return {"CATRINAGbwSource": src,
            "Molecule": {"Atoms": atoms, "BaseName": Path(g.path).stem, "Charge": charge, "Multiplicity": mult,
                         "CoordinateUnits": "Bohr", "HFTyp": hftyp(g), "MolecularOrbitals": {"MOs": mos},
                         "S-Matrix": S.tolist(), "T-Matrix": T.tolist(), "V-Matrix": V.tolist(),
                         "H-Matrix": (T + V).tolist()}}


def check(g: GBW, S: np.ndarray) -> dict:
    """Orthonormality of the ORCA orbitals in the overlap built from the .gbw basis (independent check
    of geometry, basis, AO order, phases and normalization) and the electron count."""
    out = {"PASS": True}
    for op in range(g.nops):
        C = g.C[op]
        occ = g.occ[op] > 1e-12
        M = C.T @ S @ C
        e_all = float(np.max(np.abs(M - np.eye(g.dim))))
        Mo = M[np.ix_(occ, occ)]
        e_occ = float(np.max(np.abs(Mo - np.eye(Mo.shape[0])))) if Mo.size else 0.0
        out[f"op{op}"] = {"max_orthonormality_error_all": e_all, "max_orthonormality_error_occupied": e_occ}
        if e_occ > 1e-6:
            out["PASS"] = False
    out["electrons"] = g.nelectron
    if abs(g.nelectron - round(g.nelectron)) > 1e-8:
        out["PASS"] = False
    return out


def write_container(gbw_path, out_path) -> dict:
    """Read ``gbw_path`` and write the container to ``out_path``; returns the provenance block."""
    g = read(gbw_path)
    if any(a.charge == 0 for a in g.atoms):
        raise GBWError(f"{Path(gbw_path).name}: ghost atoms (zero nuclear charge) are not supported")
    if g.has_ecp or any(a.charge != a.Z for a in g.atoms):
        raise GBWError(f"{Path(gbw_path).name}: the calculation uses effective core potentials; CATRINA needs an "
                       "all-electron basis (the relativistic density of the core is analysed)")
    data = to_container(g)
    if not data["CATRINAGbwSource"]["check"]["PASS"]:
        raise GBWError(f"{Path(gbw_path).name}: the orbitals read are not orthonormal in the basis read "
                       f"({data['CATRINAGbwSource']['check']}); the file layout is not understood")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(data))
    return data["CATRINAGbwSource"]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="catrina-gbw", description="Read an ORCA .gbw file without ORCA: "
                                 "summary, or the container (orca_2json layout) for the engine.")
    ap.add_argument("gbw")
    ap.add_argument("--json", help="write the container to this file")
    a = ap.parse_args(argv)
    g = read(a.gbw)
    print(f"{Path(a.gbw).name}: {len(g.atoms)} atoms, {g.dim} basis functions, {g.nops} operator(s) ({hftyp(g)}), "
          f"{g.nelectron:g} electrons, multiplicity {multiplicity(g)}, ECP: {'yes' if g.has_ecp else 'no'}")
    for a_ in g.atoms:
        print(f"  {a_.symbol:2s} Z={a_.Z:3d}  {a_.coords[0]:14.8f} {a_.coords[1]:14.8f} {a_.coords[2]:14.8f} bohr  "
              f"{len(a_.shells)} shells")
    if a.json:
        src = write_container(a.gbw, a.json)
        print(f"container written: {a.json}; check {src['check']}")


if __name__ == "__main__":
    main()
