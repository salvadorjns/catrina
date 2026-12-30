"""Two small tools that work on the file of any program CATRINA reads (catrina.wavefunction_io).

``catrina-convert FILE``   what the file holds (program, geometry, basis, orbitals, check) and, on request,
                           the geometry as .xyz, the wave function as a Molden file, or the CATRINA source
                           container (.json) that the QTAIM engine starts from.
``catrina-geom FILE``      geometry analysis without any calculation: formula, mass, centre of mass, bond
                           lengths, angles and dihedrals of the bonded atoms, principal moments of inertia,
                           rotational constants, point group and nuclear repulsion energy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from catrina import wavefunction_io as W

BOHR_IN_ANGSTROM = 0.529177210903


# ------------------------------------------------------------------------------------- convert
def convert_main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-convert", description=__doc__.split("\n\n")[0] + "\n\n" +
                                 "Readable: " + W.ALL_FILTER.split("(", 1)[1].rstrip(")"),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="file of CATRINA or of another program")
    ap.add_argument("--xyz", help="write the geometry to this .xyz file")
    ap.add_argument("--molden", help="write the wave function (geometry, basis, orbitals) to this Molden file")
    ap.add_argument("--container", help="write the CATRINA source container (.json) used by the QTAIM engine")
    ap.add_argument("--json", help="write the description of the file as JSON")
    ap.add_argument("--trexio", help="write geometry, basis, orbitals and AO integrals to this TREXIO (.h5) file; "
                    "the SCF energy is then rebuilt from the file with the TREXIO library alone as a check")
    ap.add_argument("--trexio-no-integrals", action="store_true", help="--trexio without the AO integrals")
    ap.add_argument("--qcschema", help="FILE is a catrina-scf result (*_scf.json): write it as a QCSchema "
                    "AtomicResult (validated with qcelemental when installed)")
    a = ap.parse_args(argv)
    if a.qcschema:
        from catrina import interop as I
        d = I.qcschema_result(a.file)
        try:
            I.validate_qcschema(d)
            note = "validated with qcelemental (MolSSI)"
        except RuntimeError as exc:
            note = str(exc)
        Path(a.qcschema).write_text(json.dumps(d, indent=1))
        print(f"QCSchema AtomicResult written: {a.qcschema} ({note})")
        return 0
    info = describe(a.file)
    print(info["text"])
    if a.xyz:
        g = W.geometry(a.file)
        write_xyz(a.xyz, g)
        print(f"geometry written: {a.xyz}")
    if a.molden or a.container:
        wf = W.wavefunction(a.file)
        if a.molden:
            write_molden(a.molden, wf)
            print(f"wave function written: {a.molden}")
        if a.container:
            W.container(wf, a.container)
            print(f"CATRINA source container written: {a.container}")
    if a.trexio:
        from catrina import interop as I
        wf = W.wavefunction(a.file)
        mf = I.write_trexio(wf, a.trexio, integrals=not a.trexio_no_integrals, source=a.file)
        print(f"TREXIO file written: {a.trexio} (E of the orbitals {mf.e_tot:.10f} Eh)")
        if not a.trexio_no_integrals:
            chk = I.trexio_energy(a.trexio)
            ok = abs(chk["e_tot"] - mf.e_tot) < 1e-8 and chk["orthonormality_error"] < 1e-8
            print(f"  check with the TREXIO library alone: E = {chk['e_tot']:.10f} Eh, orbitals orthonormal to "
                  f"{chk['orthonormality_error']:.1e} -> {'PASS' if ok else 'FAIL'}")
            info["trexio_check"] = dict(chk, e_orbitals=mf.e_tot, PASS=ok)
    if a.json:
        Path(a.json).write_text(json.dumps(info, indent=1, default=str))
    return 0


def describe(path) -> dict:
    """What the file holds, in words and as data."""
    path = Path(path)
    out = {"file": str(path)}
    r = W.read(path)
    if isinstance(r, W.Geometry):
        out.update(kind="geometry", atoms=len(r.symbols), charge=r.charge, multiplicity=r.multiplicity,
                   energy=r.energy, source=r.source)
        out["text"] = (f"{path.name}: geometry of {len(r.symbols)} atoms ({formula(r.symbols)}), charge "
                       f"{r.charge if r.charge is not None else '?'}, multiplicity "
                       f"{r.multiplicity if r.multiplicity is not None else '?'}"
                       + (f", E = {r.energy:.8f} Eh" if r.energy is not None else "") + f"\n  source: {r.source}\n"
                       "  CATRINA can start from this geometry: any calculation from scratch (choose method and basis).")
        return out
    try:
        wf = W.convert(r)
    except Exception as exc:
        out.update(kind="geometry", note=str(exc))
        g = W.geometry(path)
        out["text"] = (f"{path.name}: {r.program} {r.fmt}; geometry of {len(g.symbols)} atoms; the orbitals could not "
                       f"be used ({exc}).")
        return out
    from pyscf.data import elements
    syms = [elements.ELEMENTS[int(z)] for z in r.Z]
    out.update(kind="wavefunction", program=r.program, format=r.fmt, atoms=len(r.Z), basis_functions=wf.mol.nao_nr(),
               cartesian=bool(wf.mol.cart), reference=r.kind, charge=r.charge, multiplicity=r.multiplicity,
               energy=r.energy, method=r.method, basis=r.basis_name, ecp=r.ecp, check=wf.check,
               convention=wf.convention, notes=r.notes)
    usable = ("yes" if not r.ecp else "no (effective core potentials: CATRINA analyses all-electron densities; "
              "start from the geometry with an all-electron basis instead)")
    out["text"] = (
        f"{path.name}: {r.program} {r.fmt} file\n"
        f"  molecule: {formula(syms)}, {len(r.Z)} atoms, charge {r.charge}, multiplicity {r.multiplicity}\n"
        f"  basis: {wf.mol.nao_nr()} {'Cartesian' if wf.mol.cart else 'spherical'} functions"
        + (f" ({r.basis_name})" if r.basis_name else "") + ("; effective core potentials" if r.ecp else "") + "\n"
        f"  orbitals: {r.kind}" + (f", {r.method}" if r.method else "")
        + (f", E = {r.energy:.8f} Eh" if r.energy is not None else "") + "\n"
        f"  check: orbitals orthonormal in the basis read to {wf.check['worst']:.1e} "
        f"({'PASS' if wf.check['PASS'] else 'FAIL'}); conventions {wf.convention}\n"
        + "".join(f"  note: {n}\n" for n in r.notes) +
        f"  usable as the starting point of a CATRINA QTAIM calculation: {usable}\n"
        "  usable as geometry (and starting guess) of any CATRINA calculation: yes")
    return out


def write_xyz(path, g: W.Geometry):
    lines = [str(len(g.symbols)), f"{g.title or 'from ' + g.source}"
             + (f" charge={g.charge}" if g.charge is not None else "")
             + (f" mult={g.multiplicity}" if g.multiplicity is not None else "")]
    for s, (x, y, z) in zip(g.symbols, np.asarray(g.coords) * BOHR_IN_ANGSTROM):
        lines.append(f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_molden(path, wf: W.Wavefunction):
    from pyscf.tools import molden
    with open(path, "w") as fh:
        molden.header(wf.mol, fh)
        for k, (c, o, e) in enumerate(zip(wf.C, wf.occ, wf.energies)):
            spin = "Alpha" if k == 0 else "Beta"
            molden.orbital_coeff(wf.mol, fh, c, ene=np.asarray(e)[:c.shape[1]] if len(e) >= c.shape[1] else None,
                                 occ=np.asarray(o)[:c.shape[1]], spin=spin)


# ------------------------------------------------------------------------------------ geometry
COVALENT_RADII = None


def _radii():
    global COVALENT_RADII
    if COVALENT_RADII is None:
        from pyscf.data import radii
        COVALENT_RADII = radii.COVALENT                     # bohr, indexed by Z
    return COVALENT_RADII


def formula(symbols) -> str:
    from collections import Counter
    c = Counter(symbols)
    order = (["C", "H"] if "C" in c else []) + sorted(k for k in c if k not in (("C", "H") if "C" in c else ()))
    return "".join(f"{k}{c[k] if c[k] > 1 else ''}" for k in order)


def analyse(symbols, coords_bohr, charge=None, multiplicity=None, bond_scale=1.2) -> dict:
    from pyscf.data import elements
    from pyscf import gto, symm
    X = np.asarray(coords_bohr, float)
    n = len(symbols)
    Z = [int(elements.charge(s)) for s in symbols]
    # the most abundant isotope of each element (as the frequencies and the IRC): rotational constants belong to
    # one isotopologue (12C16O, not an average); the molecular weight is reported separately
    masses = np.array([elements.COMMON_ISOTOPE_MASSES[z] for z in Z])
    weight = float(sum(elements.MASSES[z] for z in Z))
    com = masses @ X / masses.sum()
    R = np.linalg.norm(X[:, None] - X[None], axis=2)
    rad = _radii()
    bonds = [(i, j) for i, j in itertools.combinations(range(n), 2) if R[i, j] < bond_scale * (rad[Z[i]] + rad[Z[j]])]
    nb = {i: set() for i in range(n)}
    for i, j in bonds:
        nb[i].add(j); nb[j].add(i)

    def ang(i, j, k):
        a, b = X[i] - X[j], X[k] - X[j]
        return math.degrees(math.acos(max(-1.0, min(1.0, a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))))

    def dih(i, j, k, l):
        b0, b1, b2 = X[i] - X[j], X[k] - X[j], X[l] - X[k]
        b1n = b1 / np.linalg.norm(b1)
        v = b0 - (b0 @ b1n) * b1n
        w = b2 - (b2 @ b1n) * b1n
        return math.degrees(math.atan2(np.cross(b1n, v) @ w, v @ w))
    angles = [(i, j, k, ang(i, j, k)) for j in range(n) for i, k in itertools.combinations(sorted(nb[j]), 2)]
    dihedrals = []
    for j, k in bonds:
        for i in nb[j] - {k}:
            for l in nb[k] - {j, i}:
                dihedrals.append((i, j, k, l, dih(i, j, k, l)))
    Xc = X - com
    I = sum(m * ((x @ x) * np.eye(3) - np.outer(x, x)) for m, x in zip(masses, Xc))
    mom, axes = np.linalg.eigh(I)                                   # amu bohr^2
    # rotational constants B = h / (8 pi^2 c I) ; I in amu bohr^2
    h, c_cm, amu, bohr_m = 6.62607015e-34, 2.99792458e10, 1.66053906660e-27, 0.529177210903e-10
    Bcm = [h / (8 * math.pi ** 2 * c_cm * (m * amu * bohr_m ** 2)) if m > 1e-8 else float("inf") for m in mom]
    BGHz = [b * 2.99792458e10 / 1e9 for b in Bcm]
    try:
        mol = gto.M(atom=[(s, tuple(x)) for s, x in zip(symbols, X)], unit="Bohr", basis="sto-3g",
                    spin=(sum(Z) - (charge or 0)) % 2, charge=charge or 0, symmetry=True, verbose=0)
        pg = mol.topgroup
    except Exception:
        pg = "?"
    enuc = sum(Z[i] * Z[j] / R[i, j] for i, j in itertools.combinations(range(n), 2))
    shape = "atom" if n == 1 else ("linear" if mom[0] < 1e-6 * max(mom[-1], 1e-12) else
                                   "spherical top" if np.allclose(mom, mom[0], rtol=1e-4) else
                                   "symmetric top" if (abs(mom[0] - mom[1]) < 1e-4 * mom[2] or
                                                       abs(mom[1] - mom[2]) < 1e-4 * mom[2]) else "asymmetric top")
    lab = [f"{s}{i + 1}" for i, s in enumerate(symbols)]
    A = BOHR_IN_ANGSTROM
    return {
        "formula": formula(symbols), "atoms": n, "electrons": sum(Z) - int(charge or 0), "charge": charge,
        "multiplicity": multiplicity, "mass_amu": weight, "isotopologue_mass_amu": float(masses.sum()),
        "isotopes": "most abundant isotope of each element",
        "center_of_mass_angstrom": (com * A).tolist(), "point_group": pg, "rotor": shape,
        "nuclear_repulsion_hartree": float(enuc),
        "principal_moments_amu_angstrom2": (mom * A * A).tolist(),
        "rotational_constants_cm-1": Bcm, "rotational_constants_GHz": BGHz,
        "bonds": [{"atoms": [lab[i], lab[j]], "length_angstrom": float(R[i, j] * A)} for i, j in bonds],
        "angles": [{"atoms": [lab[i], lab[j], lab[k]], "degrees": float(v)} for i, j, k, v in angles],
        "dihedrals": [{"atoms": [lab[i], lab[j], lab[k], lab[l]], "degrees": float(v)} for i, j, k, l, v in dihedrals],
        "coordinates_angstrom": [[lab[i]] + (X[i] * A).tolist() for i in range(n)],
        "bond_criterion": f"R < {bond_scale} x (sum of covalent radii)",
    }


def report(d: dict) -> str:
    L = [f"{d['formula']}: {d['atoms']} atoms, {d['electrons']} electrons, mass {d['mass_amu']:.5f} amu, "
         f"point group {d['point_group']} ({d['rotor']})",
         f"nuclear repulsion energy {d['nuclear_repulsion_hartree']:.10f} Eh",
         "principal moments (amu Å²): " + "  ".join(f"{m:.5f}" for m in d["principal_moments_amu_angstrom2"]),
         "rotational constants (cm⁻¹): " + "  ".join(f"{b:.6f}" if math.isfinite(b) else "inf"
                                                    for b in d["rotational_constants_cm-1"]),
         "", "Coordinates (Å)"]
    L += [f"  {a:6s} {x:14.8f} {y:14.8f} {z:14.8f}" for a, x, y, z in d["coordinates_angstrom"]]
    L += ["", f"Bonds ({d['bond_criterion']})"] + [f"  {'-'.join(b['atoms']):14s} {b['length_angstrom']:10.5f} Å"
                                                    for b in d["bonds"]]
    if d["angles"]:
        L += ["", "Angles"] + [f"  {'-'.join(a['atoms']):18s} {a['degrees']:10.3f}°" for a in d["angles"]]
    if d["dihedrals"]:
        L += ["", "Dihedrals"] + [f"  {'-'.join(a['atoms']):22s} {a['degrees']:10.3f}°" for a in d["dihedrals"]]
    return "\n".join(L)


def geom_main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-geom", description="Geometry analysis of any file CATRINA reads "
                                 "(no calculation): bonds, angles, dihedrals, inertia, rotational constants, "
                                 "point group, nuclear repulsion.")
    ap.add_argument("file", help="structure or file of another program (geometry of the last step is used)")
    ap.add_argument("--bond-scale", type=float, default=1.2, help="bond if R < scale x (sum of covalent radii)")
    ap.add_argument("--json", help="also write the analysis as JSON")
    ap.add_argument("--xyz", help="also write the geometry as .xyz")
    a = ap.parse_args(argv)
    g = W.geometry(a.file)
    d = analyse(g.symbols, g.coords, g.charge, g.multiplicity, a.bond_scale)
    d["source"] = g.source
    print(f"{Path(a.file).name} — {g.source}")
    print(report(d))
    if a.json:
        Path(a.json).write_text(json.dumps(d, indent=1))
        print(f"\nwritten: {a.json}")
    if a.xyz:
        write_xyz(a.xyz, g)
        print(f"written: {a.xyz}")
    return 0


if __name__ == "__main__":
    geom_main()
