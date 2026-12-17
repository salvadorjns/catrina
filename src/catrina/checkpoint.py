"""CATRINA checkpoint files (``.cchk``): restart and reuse a calculation, like Gaussian's .chk or ORCA's .gbw.

A ``.cchk`` holds the molecule (geometry - the optimized one when the run optimized it -, charge, multiplicity, the
complete basis, finite nuclei), the method, the converged orbitals, occupations, orbital energies and density
matrix, the energy, and natural orbitals when they were computed. It is a NumPy ``.npz`` archive (portable,
no pickles) with one JSON header.

    catrina-scf h2.xyz --method rks --xc pbe0 --optimize          # writes h2_rks.cchk
    catrina-scf h2_rks.cchk --method rks --xc b3lyp --nmr         # geometry and starting orbitals from it
    catrina-scf h2.xyz --method dhf --guess-from h2_dhf.cchk      # restart a four-component SCF
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np

FORMAT = "catrina-checkpoint"
VERSION = 1
BOHR = 0.529177210903


def is_checkpoint(path) -> bool:
    p = Path(str(path))
    if p.suffix.lower() != ".cchk" or not p.is_file():
        return False
    try:
        with zipfile.ZipFile(p) as z:
            return "header.npy" in z.namelist()
    except Exception:
        return False


def write(path, mol, *, method, xc=None, hamiltonian="nr", basis_spec="", e_tot=None, converged=None,
          mo_coeff=None, mo_occ=None, mo_energy=None, dm=None, coords_bohr=None, extra_arrays=None, info=None,
          n_negative_energy=0):
    """Write a checkpoint. ``coords_bohr`` (e.g. the optimized geometry) replaces the coordinates of ``mol``."""
    from catrina import __version__
    header = {"format": FORMAT, "version": VERSION, "catrina": __version__, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
              "method": method, "xc": xc, "hamiltonian": hamiltonian, "basis_spec": basis_spec,
              "e_tot": None if e_tot is None else float(e_tot), "converged": converged,
              "charge": int(mol.charge), "multiplicity": int(mol.spin) + 1, "natm": int(mol.natm),
              "symbols": [mol.atom_pure_symbol(i) for i in range(mol.natm)], "nao": int(mol.nao_nr()),
              "n_negative_energy": int(n_negative_energy), "mol": mol.dumps(), "info": info or {},
              "geometry_kind": ("optimization step %d (not finished)" % (info or {}).get("step", 0)
                                if (info or {}).get("optimization_in_progress") else
                                "optimized" if coords_bohr is not None else "input")}
    arrays = {"header": np.frombuffer(json.dumps(header, default=str).encode(), dtype=np.uint8),
              "coords_bohr": np.asarray(coords_bohr if coords_bohr is not None else mol.atom_coords(), float),
              "coords_bohr_scf": np.asarray(mol.atom_coords(), float)}           # geometry of the orbitals
    for k, v in (("mo_coeff", mo_coeff), ("mo_occ", mo_occ), ("mo_energy", mo_energy), ("dm", dm)):
        if v is not None:
            arrays[k] = np.asarray(v)
    for k, v in (extra_arrays or {}).items():
        if v is not None:
            arrays[k] = np.asarray(v)
    p = Path(path)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    tmp = p.with_suffix(".cchk.tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(p)
    return p


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.arrays = {k: z[k] for k in z.files}
        self.header = json.loads(bytes(self.arrays.pop("header")).decode())
        if self.header.get("format") != FORMAT:
            raise ValueError(f"{self.path.name} is not a CATRINA checkpoint")

    def __getattr__(self, k):
        if k in ("arrays", "header", "path"):
            raise AttributeError(k)
        if k in self.arrays:
            return self.arrays[k]
        if k in self.header:
            return self.header[k]
        raise AttributeError(k)

    def get(self, k, default=None):
        return self.arrays.get(k, self.header.get(k, default))

    def mol(self, geometry=True):
        """The PySCF molecule of the checkpoint (its basis), at the stored (optimized) geometry."""
        from pyscf import gto
        m = gto.loads(self.header["mol"])
        if geometry:
            m.set_geom_(self.arrays["coords_bohr"], unit="Bohr")
        return m

    def summary(self):
        h = self.header
        return (f"{self.path.name}: {h['method']}{'/' + h['xc'] if h.get('xc') else ''} ({h.get('hamiltonian')}), "
                f"{''.join(h['symbols'])}, charge {h['charge']}, multiplicity {h['multiplicity']}, "
                f"E = {h['e_tot']} Eh, {h['geometry_kind']} geometry, CATRINA {h['catrina']}, {h['written']}")


def load(path) -> Checkpoint:
    return Checkpoint(path)


def molecule(path, charge=None, multiplicity=None):
    """A catrina Molecule (geometry, charge, multiplicity) from a checkpoint."""
    from catrina.molecule import Molecule
    c = Checkpoint(path)
    xyz = np.asarray(c.arrays["coords_bohr"], float)            # Molecule keeps bohr
    return Molecule(list(c.header["symbols"]), xyz, int(c.header["charge"] if charge is None else charge),
                    int(c.header["multiplicity"] if multiplicity is None else multiplicity), {},
                    title=f"from {c.path.name}", source=c.summary())


def restart_density(path, mol, method, log=print):
    """Starting density for ``method`` on ``mol`` from a checkpoint: used as is when it has the same kind of state
    and the same basis, projected (nonrelativistic r/u methods) otherwise; None when it cannot be used."""
    c = Checkpoint(path)
    dm = c.arrays.get("dm")
    if dm is None:
        log(f"{c.path.name}: no density in the checkpoint; standard guess")
        return None
    old = c.mol(geometry=False)
    if "coords_bohr_scf" in c.arrays:
        old.set_geom_(c.arrays["coords_bohr_scf"], unit="Bohr")
    same_basis = old.nao_nr() == mol.nao_nr() and old.natm == mol.natm and all(
        old.atom_pure_symbol(i) == mol.atom_pure_symbol(i) for i in range(mol.natm)) and str(old._basis) == str(mol._basis)
    same_geom = same_basis and np.abs(old.atom_coords() - mol.atom_coords()).max() < 1e-6
    fam = lambda m: {"rhf": "r", "rks": "r", "uhf": "u", "uks": "u", "ghf": "g", "gks": "g", "dhf": "d", "dks": "d"}[m]
    fo, fn = fam(c.header["method"]), fam(method)
    if same_basis and fo == fn and mol.charge == old.charge and mol.spin == old.spin and (same_geom or fn in ("g", "d")):
        if not same_geom:
            log(f"{c.path.name}: orbitals of another geometry used as the starting guess")
        log(f"starting density: {c.summary()}")
        return np.asarray(dm)
    if fn in ("r", "u") and fo in ("r", "u", "g"):
        from pyscf.scf import addons
        D = np.asarray(dm)
        if fo == "g":
            n = old.nao_nr()
            Da, Db = D[:n, :n].real, D[n:, n:].real
            dms = [Da, Db]
        elif D.ndim == 3:
            dms = [D[0], D[1]]
        else:
            dms = [D / 2, D / 2]
        dms = [addons.project_dm_nr2nr(old, d, mol) for d in dms]
        log(f"starting density projected from {c.summary()}")
        return dms[0] + dms[1] if fn == "r" else np.array(dms)
    log(f"{c.path.name}: a {c.header['method']} checkpoint cannot start a {method} SCF in another basis or state; "
        f"standard guess (its geometry can still be used)")
    return None
