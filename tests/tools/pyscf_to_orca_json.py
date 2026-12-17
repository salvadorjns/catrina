"""Test harness: write an orca_2json-format export from a PySCF RHF (closed shell) or UHF (open shell) calculation.

Used to validate CATRINA's correlated-QTAIM machinery on molecules for which no ORCA .gbw is at hand
(ORCA cannot be redistributed).  The file follows the layout of orca_2json (ORCA 6): atoms with
basis shells (contraction coefficients that include the normalization of the primitives and of the
contracted function), RHF molecular orbitals in ORCA's AO order (p: pz, px, py; l>=2: m = 0, +1, -1,
+2, -2, ...; no phase changes for l <= 2) and the one-electron matrices S, T, V, H.

CATRINA checks the result exactly as it checks a real export (the overlap matrix rebuilt from the
basis must equal the exported one), so a wrong convention here makes the run stop.  The converter is
also checked against the real ORCA export of water (tests/tools/check_converter.py).

    python pyscf_to_orca_json.py name "H 0 0 0; H 0 0 0.74" cc-pvdz [charge] [spin]
writes name.json, name.inp and an empty name.gbw placeholder in the current folder.
"""
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf


def _orca_perm(l):
    """ORCA position k -> PySCF index within the shell."""
    if l == 0:
        return [0]
    if l == 1:
        return [2, 0, 1]
    order = [0]
    for m in range(1, l + 1):
        order += [m, -m]
    return [m + l for m in order]


def orca_ao_order(mol):
    """List of PySCF AO indices in ORCA order."""
    idx = []
    off = 0
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        nctr = mol.bas_nctr(ib)
        for _c in range(nctr):
            perm = _orca_perm(l)
            idx += [off + p for p in perm]
            off += 2 * l + 1
    return np.array(idx)


def shells(mol, ia):
    out = []
    for ib in range(mol.nbas):
        if mol.bas_atom(ib) != ia:
            continue
        l = mol.bas_angular(ib)
        exps = mol.bas_exp(ib)
        cs = mol.bas_ctr_coeff(ib)        # coefficients of normalized primitives (PySCF convention)
        for c in range(cs.shape[1]):
            # orca_2json coefficients refer to normalized primitives, contracted function normalized
            d = np.array(cs[:, c], float)
            S = np.array([[(2 * np.sqrt(a * b) / (a + b)) ** (l + 1.5) for b in exps] for a in exps])
            d = d / np.sqrt(d @ S @ d)
            out.append({"Shell": "spdfghi"[l], "Exponents": [float(a) for a in exps],
                        "Coefficients": [float(x) for x in d]})
    return out


def write(name, atom, basis, charge=0, spin=0):
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=spin, unit="Angstrom", cart=False)
    o = orca_ao_order(mol)
    if spin:
        mf = scf.UHF(mol).run(conv_tol=1e-11)
        Ca, Cb = mf.mo_coeff[0][o, :], mf.mo_coeff[1][o, :]
    else:
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        C = mf.mo_coeff[o, :]
    mats = {k: np.asarray(v)[np.ix_(o, o)] for k, v in
            (("S", mol.intor("int1e_ovlp")), ("T", mol.intor("int1e_kin")), ("V", mol.intor("int1e_nuc")))}
    mats["H"] = mats["T"] + mats["V"]
    atoms = []
    for ia in range(mol.natm):
        atoms.append({"Idx": ia, "ElementLabel": mol.atom_pure_symbol(ia), "NuclearCharge": float(mol.atom_charge(ia)),
                      "Coords": [float(x) for x in mol.atom_coord(ia, unit="Angstrom")], "Basis": shells(mol, ia)})
    if spin:
        mos = [{"MOCoefficients": [float(x) for x in Cs[:, k]], "Occupancy": float(mf.mo_occ[s_][k]),
                "OrbitalEnergy": float(mf.mo_energy[s_][k]), "Spin": lab}
               for s_, (Cs, lab) in enumerate(((Ca, "alpha"), (Cb, "beta"))) for k in range(Cs.shape[1])]
    else:
        mos = [{"MOCoefficients": [float(x) for x in C[:, k]], "Occupancy": float(mf.mo_occ[k]),
                "OrbitalEnergy": float(mf.mo_energy[k])} for k in range(C.shape[1])]
    data = {"Molecule": {"Atoms": atoms, "Charge": charge, "Multiplicity": spin + 1, "CoordinateUnits": "Angs",
                         "HFTyp": "UHF" if spin else "RHF", "MolecularOrbitals": {"MOs": mos},
                         "H-Matrix": mats["H"].tolist(), "S-Matrix": mats["S"].tolist(),
                         "T-Matrix": mats["T"].tolist(), "V-Matrix": mats["V"].tolist()}}
    Path(f"{name}.json").write_text(json.dumps(data))
    Path(f"{name}.gbw").write_bytes(b"")
    lines = [f"! {'UHF' if spin else 'HF'} {basis} NoECP", f"* xyz {charge} {spin + 1}"]
    for ia in range(mol.natm):
        x, y, z = mol.atom_coord(ia, unit="Angstrom")
        lines.append(f"{mol.atom_pure_symbol(ia)} {x:.8f} {y:.8f} {z:.8f}")
    lines.append("*")
    Path(f"{name}.inp").write_text("\n".join(lines) + "\n")
    print(f"{name}: E(RHF)={mf.e_tot:.10f}  nao={mol.nao_nr()}")
    return mf


if __name__ == "__main__":
    a = sys.argv
    write(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 0, int(a[5]) if len(a) > 5 else 0)
