#!/usr/bin/env python3
"""Synthetic ORCA ``orca_2json`` export generated with PySCF (test harness only).

Purpose
-------
qtaim_soc.py needs the files that ORCA produces: ``<name>.gbw`` (only hashed),
``<name>.inp`` (source Hamiltonian) and ``<name>.json`` (the orca_2json export with
geometry, basis, MOs and the one-electron matrices S, T, V, H).  On a machine
without ORCA this script produces an equivalent, *self-consistent* export from a
PySCF non-relativistic SCF in the same basis, written in ORCA's conventions:

* shells in the order of the basis definition, one contraction per record;
* real spherical harmonics in ORCA order m = 0, +1, -1, +2, -2, ... (p: z, x, y);
* ORCA phases (|m| >= 3 functions of f/g shells carry an extra minus sign);
* all AO matrices and MO coefficients transformed consistently.

qtaim_soc.py certifies the ORCA->PySCF AO mapping on the exported overlap matrix,
so any inconsistency in this file would be detected, never silently accepted.

usage:
  python3 make_synthetic_export.py NAME --xyz "Li 0 0 0; H 0 0 1.599" --basis jorge-TZP-ZORA \
         [--charge 0] [--mult 1] [--outdir DIR]
"""
import argparse, json
from pathlib import Path
import numpy as np
from pyscf import gto, scf

L_LETTER = "spdfghi"


def bse_basis(name, elements):
    """Basis dictionary {element: pyscf-basis} from the Basis Set Exchange (offline package)."""
    import basis_set_exchange as bse
    out = {}
    for el in sorted(set(elements)):
        out[el] = gto.parse(bse.get_basis(name, elements=[el], fmt="nwchem", header=False))
    return out


def orca_local_order(l):
    """PySCF component index for each ORCA component of an l shell (ORCA order)."""
    if l == 0:
        return [0]
    if l == 1:
        return [2, 0, 1]                      # ORCA pz, px, py  <- PySCF px, py, pz
    order = [0]
    for m in range(1, l + 1):
        order += [m, -m]
    return [m + l for m in order]             # PySCF stores m = -l..l


def orca_local_sign(l):
    """ORCA phase of each component in ORCA order (|m|>=3 negated for f, g, ...)."""
    signs = [1.0]
    for m in range(1, l + 1):
        s = -1.0 if m >= 3 else 1.0
        signs += [s, s]
    return signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--xyz", required=True, help="'El x y z; El x y z' in angstrom")
    ap.add_argument("--basis", required=True, help="BSE basis name or PySCF basis name")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--uhf", action="store_true", help="force UHF even for singlets")
    a = ap.parse_args()

    atoms = [x.split() for x in a.xyz.split(";") if x.strip()]
    elements = [t[0] for t in atoms]
    try:
        basis = bse_basis(a.basis, elements)
    except Exception:
        basis = a.basis
    mol = gto.M(atom=[[t[0], tuple(map(float, t[1:4]))] for t in atoms], basis=basis,
                charge=a.charge, spin=a.mult - 1, unit="Angstrom", cart=False, verbose=0)

    # ---- non-relativistic source SCF (only the initial guess of the 4c run) ----
    uhf = a.uhf or a.mult != 1
    mf = (scf.UHF(mol) if uhf else scf.RHF(mol))
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        mf = mf.newton(); mf.kernel()
    assert mf.converged, "source SCF did not converge"

    # ---- ORCA <-> PySCF AO transform: orca_vec = M @ pyscf_vec ----------------
    nao = mol.nao_nr()
    M = np.zeros((nao, nao))
    shells_by_atom = {i: [] for i in range(mol.natm)}
    row = 0
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib); nctr = mol.bas_nctr(ib); ia = mol.bas_atom(ib)
        p0 = int(mol.ao_loc_nr()[ib])
        exps = mol.bas_exp(ib)
        # raw (input) contraction coefficients from the basis definition
        cs = np.asarray(mol._libcint_ctr_coeff(ib))      # normalized-primitive coefficients
        for ic in range(nctr):
            order = orca_local_order(l); sg = orca_local_sign(l)
            for k, (pc, s) in enumerate(zip(order, sg)):
                M[row + k, p0 + ic * (2 * l + 1) + pc] = s
            # PySCF returns coefficients for normalized primitives; ORCA's JSON stores the
            # same kind of coefficients up to a common factor, which the importer renormalizes.
            prim_norm = gto.gto_norm(l, exps)
            shells_by_atom[ia].append({"Shell": L_LETTER[l],
                                       "Exponents": [float(x) for x in exps],
                                       "Coefficients": [float(x) for x in cs[:, ic] / prim_norm]})
            row += 2 * l + 1
    assert row == nao

    S = mol.intor("int1e_ovlp"); T = mol.intor("int1e_kin"); V = mol.intor("int1e_nuc")
    H = T + V
    tr = lambda X: (M @ X @ M.T).tolist()

    if uhf:
        mos = []
        for spin, tag in ((0, "alpha"), (1, "beta")):
            C = M @ mf.mo_coeff[spin]
            for k in range(nao):
                mos.append({"MOCoefficients": C[:, k].tolist(), "Occupancy": float(mf.mo_occ[spin][k]),
                            "OrbitalEnergy": float(mf.mo_energy[spin][k])})
        hftyp = "UHF"
    else:
        C = M @ mf.mo_coeff
        mos = [{"MOCoefficients": C[:, k].tolist(), "Occupancy": float(mf.mo_occ[k]),
                "OrbitalEnergy": float(mf.mo_energy[k])} for k in range(nao)]
        hftyp = "RHF"

    xyz = mol.atom_coords(unit="Angstrom")
    js_atoms = []
    for ia in range(mol.natm):
        js_atoms.append({"Idx": ia, "ElementLabel": mol.atom_pure_symbol(ia),
                         "NuclearCharge": float(mol.atom_charge(ia)),
                         "Coords": [float(x) for x in xyz[ia]],
                         "Basis": shells_by_atom[ia]})
    data = {"Molecule": {"Atoms": js_atoms, "Charge": a.charge, "Multiplicity": a.mult,
                         "CoordinateUnits": "Angs", "HFTyp": hftyp,
                         "MolecularOrbitals": {"MOs": mos},
                         "H-Matrix": tr(H), "S-Matrix": tr(S), "T-Matrix": tr(T), "V-Matrix": tr(V)}}
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(data), encoding="utf-8")
    (out / f"{a.name}.gbw").write_bytes(b"SYNTHETIC-GBW-PLACEHOLDER " + a.name.encode() + json.dumps(atoms).encode())
    geo = "\n".join(f"{t[0]} {t[1]} {t[2]} {t[3]}" for t in atoms)
    (out / f"{a.name}.inp").write_text(f"! HF NoECP\n* xyz {a.charge} {a.mult}\n{geo}\n*\n", encoding="utf-8")
    print(f"{a.name}: nao={nao} E_HF={mf.e_tot:.10f} {hftyp} -> {out}")


if __name__ == "__main__":
    main()
