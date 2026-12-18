"""Native calculation set-up: structure -> basis -> reference orbitals, without ORCA.

``prepare(structure, basis, ...)`` builds the CATRINA source container ``<name>.json`` from which the
engine starts the four-component Dirac-Hartree-Fock calculation:

1. the molecule (``catrina.molecule``) and the basis of every element from the Basis Set Exchange
   library (``catrina.basis_registry``), all-electron only;
2. a reference SCF in the same process with PySCF (no external program): RHF for closed shells,
   UHF for open shells, nonrelativistic (point nucleus) by default.  These orbitals are only the
   starting guess and the audit reference of the 4c calculation; the analysed state is always the
   converged 4c DHF state;
3. the container: atoms with their basis shells, reference MOs, overlap and one-electron matrices,
   plus a ``CATRINANativeSource`` block with the full provenance (molecule, basis references and
   checksums, nuclear model, reference SCF, software versions).

Implementation note (stage 1 of the ORCA decoupling): the container uses the same layout as the
orca_2json export that the engine already reads and audits (AO order p: z,x,y; l>=2: m = 0,+1,-1,...),
so the validated engine path is reused unchanged; it is written and read by CATRINA only and needs
no ORCA installation.  Stage 2 (planned) passes the PySCF objects to the engine without a file.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

SCHEMA = "catrina-native-source-v1"


def _orca_perm(l):
    if l == 0:
        return [0]
    if l == 1:
        return [2, 0, 1]
    order = [0]
    for m in range(1, l + 1):
        order += [m, -m]
    return [m + l for m in order]


def container_ao_order(mol):
    """PySCF spherical AO indices in the container order."""
    idx, off = [], 0
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        for _c in range(mol.bas_nctr(ib)):
            idx += [off + p for p in _orca_perm(l)]
            off += 2 * l + 1
    return np.array(idx)


def _orca_signs(l):
    """ORCA's phase of the real spherical components in container order (m = 0, +1, -1, ...), from the engine's
    deterministic ORCA->PySCF map (catrina.engine.core): -1 for some |m| >= 3 components."""
    from catrina.engine.core import _qtaim_deterministic_orca_pyscf_angular_transform
    O, _ = _qtaim_deterministic_orca_pyscf_angular_transform(int(l))
    return [float(O[i, j]) for j, i in enumerate(_orca_perm(l))]


def container_ao_signs(mol):
    """Signs of the container AOs relative to the PySCF AOs (container order): X_c = s_i s_j X[o_i, o_j]."""
    out = []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        for _c in range(mol.bas_nctr(ib)):
            out += _orca_signs(l)
    return np.array(out)


def _shells(mol, ia):
    out = []
    for ib in range(mol.nbas):
        if mol.bas_atom(ib) != ia:
            continue
        l = mol.bas_angular(ib)
        exps = mol.bas_exp(ib)
        cs = mol.bas_ctr_coeff(ib)               # coefficients of normalized primitives
        S = np.array([[(2 * np.sqrt(a * b) / (a + b)) ** (l + 1.5) for b in exps] for a in exps])
        for c in range(cs.shape[1]):
            d = np.array(cs[:, c], float)
            d = d / np.sqrt(d @ S @ d)               # contracted function normalized
            out.append({"Shell": "spdfghiklm"[l], "Exponents": [float(a) for a in exps],
                        "Coefficients": [float(x) for x in d]})
    return out


def build_pyscf_molecule(molecule, basis_spec: str, *, finite_nucleus: bool = False, mass_overrides=None):
    """PySCF Mole (bohr, spherical) of a catrina Molecule with BSE basis; returns (mol, basis provenance)."""
    from pyscf import gto
    from catrina import basis_registry, nuclear
    basis, bprov = basis_registry.assign(molecule.symbols, basis_spec)
    atoms = molecule.pyscf_atoms()
    mol = gto.Mole()
    mol.atom = atoms
    mol.unit = "Bohr"
    mol.basis = {lab: basis[lab.split("^")[0]] for lab, _ in atoms}
    mol.charge = int(molecule.charge)
    mol.spin = int(molecule.spin)
    mol.cart = False
    mol.verbose = 0
    if finite_nucleus:
        mol.nucmod = {lab: "G" for lab, _ in atoms}
    mol.build()
    nuc = None
    if finite_nucleus:
        ov = dict(molecule.mass_numbers or {})
        ov.update(mass_overrides or {})
        nuc = nuclear.apply_to_mole(mol, ov)
    return mol, bprov, nuc


def reference_scf(mol, method: str = "auto", conv_tol: float = 1e-10, max_cycle: int = 200, log=print):
    """Nonrelativistic reference SCF (RHF closed shell, UHF open shell) in-process with PySCF.

    For atoms beyond Kr the default SCF guess is the PySCF 'atom' guess (spherically averaged
    atomic HF densities), which is far more robust than 'minao' for heavy elements."""
    from pyscf import scf
    method = method.lower()
    if method == "auto":
        method = "uhf" if mol.spin else "rhf"
    mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    if max(mol.atom_charges()) > 36:
        mf.init_guess = "atom"
    t0 = time.perf_counter()
    mf.kernel()
    if not mf.converged:
        log(f"reference {method.upper()} not converged in {max_cycle} cycles; trying second-order SCF")
        mf = mf.newton()
        mf.conv_tol = conv_tol
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    if not mf.converged:
        raise RuntimeError(f"reference {method.upper()} SCF did not converge")
    return mf, method, time.perf_counter() - t0


def write_container(path: Path, molecule, mol, mf, method, bprov, nuc, scf_seconds, extra=None):
    import pyscf
    o = container_ao_order(mol)
    sg = container_ao_signs(mol)                  # ORCA phases of f, g, ... (|m| >= 3): without them the engine's
    S = mol.intor("int1e_ovlp")                   # AO map fails for any basis with f functions (PbH4 x2c-SVPall)
    T = mol.intor("int1e_kin")
    V = mol.intor("int1e_nuc")
    mats = {k: sg[:, None] * np.asarray(v)[np.ix_(o, o)] * sg[None, :] for k, v in (("S", S), ("T", T), ("V", V))}
    mats["H"] = mats["T"] + mats["V"]
    atoms = []
    for ia in range(mol.natm):
        atoms.append({"Idx": ia, "ElementLabel": mol.atom_pure_symbol(ia), "NuclearCharge": float(mol.atom_charge(ia)),
                      "Coords": [float(x) for x in mol.atom_coord(ia)], "Basis": _shells(mol, ia)})
    if method == "uhf":
        mos = [{"MOCoefficients": [float(x) for x in sg * np.asarray(mf.mo_coeff[s])[o, k]],
                "Occupancy": float(mf.mo_occ[s][k]), "OrbitalEnergy": float(mf.mo_energy[s][k]), "Spin": lab}
               for s, lab in ((0, "alpha"), (1, "beta")) for k in range(mf.mo_coeff[s].shape[1])]
        hftyp = "UHF"
    else:
        C = sg[:, None] * np.asarray(mf.mo_coeff)[o, :]
        mos = [{"MOCoefficients": [float(x) for x in C[:, k]], "Occupancy": float(mf.mo_occ[k]),
                "OrbitalEnergy": float(mf.mo_energy[k])} for k in range(C.shape[1])]
        hftyp = "ROHF" if method == "rohf" else "RHF"
    native = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "molecule": molecule.to_dict(), "basis": bprov,
              "reference_scf": {"method": method.upper(), "hamiltonian": "nonrelativistic (Schroedinger), point nucleus",
                                "energy_hartree": float(mf.e_tot), "converged": bool(mf.converged),
                                "conv_tol": float(mf.conv_tol), "seconds": float(scf_seconds),
                                "role": "starting guess and audit reference of the 4c DHF calculation only"},
              "nuclear_model_target": nuc,
              "software": {"pyscf": pyscf.__version__, "numpy": np.__version__, "python": platform.python_version(),
                           "platform": platform.platform()},
              "ao_order": "container order (p: z,x,y; l>=2: m=0,+1,-1,...); coordinates in bohr",
              **(extra or {})}
    data = {"CATRINANativeSource": native,
            "Molecule": {"Atoms": atoms, "Charge": int(mol.charge), "Multiplicity": int(mol.spin) + 1,
                         "CoordinateUnits": "Bohr", "HFTyp": hftyp, "MolecularOrbitals": {"MOs": mos},
                         "H-Matrix": mats["H"].tolist(), "S-Matrix": mats["S"].tolist(),
                         "T-Matrix": mats["T"].tolist(), "V-Matrix": mats["V"].tolist()}}
    path = Path(path)
    path.write_text(json.dumps(data))
    return path


def prepare(structure: str, basis: str, *, outdir: Path | None = None, name: str | None = None,
            charge: int | None = None, multiplicity: int | None = None, reference: str = "auto",
            mass_numbers: dict | None = None, log=print) -> Path:
    """Structure file / 'smiles:...' -> native source container; returns its path."""
    from catrina import molecule as M
    mol_c = M.load(structure, charge=charge, multiplicity=multiplicity, mass_numbers=mass_numbers)
    if name is None:
        name = Path(structure).stem if not str(structure).lower().startswith("smiles:") else "smiles_molecule"
    outdir = Path(outdir or (Path(structure).parent if not str(structure).lower().startswith("smiles:") else Path.cwd()))
    outdir.mkdir(parents=True, exist_ok=True)
    log(f"Native set-up: {mol_c.natm} atoms, charge {mol_c.charge}, multiplicity {mol_c.multiplicity}, "
        f"{mol_c.nelectron} electrons; basis '{basis}'")
    mol, bprov, _ = build_pyscf_molecule(mol_c, basis, finite_nucleus=False)
    # nuclear model of the 4c target (recorded here; applied by the engine)
    mol_fn, _, nuc = build_pyscf_molecule(mol_c, basis, finite_nucleus=True, mass_overrides=mass_numbers)
    log(f"Basis: {mol.nao_nr()} spherical functions; reference SCF (nonrelativistic, in-process) ...")
    mf, method, secs = reference_scf(mol, reference, log=log)
    log(f"Reference {method.upper()} E = {mf.e_tot:.10f} Eh ({secs:.1f} s)")
    path = write_container(outdir / f"{name}.json", mol_c, mol, mf, method, bprov, nuc, secs)
    log(f"Native source written: {path}")
    return path


def is_native_container(path) -> bool:
    p = Path(path)
    if p.suffix.lower() != ".json" or not p.exists():
        return False
    with open(p, "rb") as fh:
        head = fh.read(200)
    return b"CATRINANativeSource" in head


def native_block(path) -> dict:
    return json.loads(Path(path).read_text())["CATRINANativeSource"]


def basis_quality(native: dict, atoms: list) -> dict:
    """All-electron evidence for the engine's heavy-atom basis gate, from the native provenance."""
    els = native.get("basis", {}).get("elements", {})
    fams = {e: (v.get("family") or "") for e, v in els.items()}
    rel_fams = {"dyall", "ano-rcc", "x2c", "dk", "sarc", "dhf", "rpf"}
    rel = sorted({f"{e}:{n}" for e, v in els.items() for n in [v.get("basis", "")]
                  if any(t in (v.get("basis", "") + fams.get(e, "")).lower() for t in rel_fams)})
    heavy = sorted({a["ElementLabel"] for a in atoms if float(a.get("NuclearCharge", 0)) >= 36})
    return {"input_exists": True, "source": "CATRINA native set-up (Basis Set Exchange)", "newgto_elements": sorted(els),
            "heavy_elements": heavy, "delecp_elements": [], "no_ecp_keyword": True, "active_ecp_evidence": [],
            "custom_heavy_basis_evidence": bool(heavy), "explicit_del_ecp_for_all_heavy_atoms": bool(heavy),
            "all_electron_evidence": True, "relativistic_basis_name_evidence": rel,
            "source_relativistic_hamiltonian": "NR", "orca_version": "not used",
            "note": "All-electron status from the Basis Set Exchange data: ECP bases are refused by catrina.basis_registry."}
