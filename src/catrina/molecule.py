"""Canonical molecule object of CATRINA and the structure readers (no external program needed).

``Molecule`` stores element symbols, Cartesian coordinates in bohr (CODATA 2018 bohr radius),
total charge, spin multiplicity, optional mass numbers (isotopes) and a free-form title.  Readers:
XYZ, MOL/SDF (V2000 and V3000 atom blocks), PDB (ATOM/HETATM), and SMILES through RDKit (3D
embedding with ETKDG and an MMFF/UFF clean-up; the geometry is a starting structure, not an
optimized one, and is labelled as such).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BOHR_IN_ANGSTROM = 0.529177210903          # CODATA 2018
ANGSTROM_TO_BOHR = 1.0 / BOHR_IN_ANGSTROM

_SYMBOLS = None


def _symbols():
    global _SYMBOLS
    if _SYMBOLS is None:
        from pyscf.data import elements
        from catrina.superheavy import extend_pyscf_elements, ZMAX
        extend_pyscf_elements()                      # Uue (119) ... Usb (172), IUPAC systematic symbols
        _SYMBOLS = {s.lower(): s for s in elements.ELEMENTS[1:ZMAX + 1]}
    return _SYMBOLS


def normalize_symbol(s: str) -> str:
    """'og' -> 'Og', '1' -> 'H', '120' -> 'Ubn'; raises for unknown elements (Z must be 1-172)."""
    s = str(s).strip()
    if s.isdigit():
        from pyscf.data import elements
        from catrina.superheavy import ZMAX
        _symbols()
        z = int(s)
        if not 1 <= z <= ZMAX:
            raise ValueError(f"atomic number {z} outside 1-{ZMAX}")
        return elements.ELEMENTS[z]
    key = "".join(ch for ch in s if ch.isalpha()).lower()
    if key not in _symbols():
        raise ValueError(f"unknown element symbol '{s}'")
    return _symbols()[key]


def atomic_number(sym: str) -> int:
    from pyscf.data import elements
    _symbols()
    return int(elements.charge(normalize_symbol(sym)))


@dataclass
class Molecule:
    symbols: list
    coords_bohr: np.ndarray
    charge: int = 0
    multiplicity: int = 1
    mass_numbers: dict = field(default_factory=dict)      # element or atom-index -> A (isotopes)
    title: str = ""
    source: str = ""                                       # where the geometry came from

    def __post_init__(self):
        self.symbols = [normalize_symbol(s) for s in self.symbols]
        self.coords_bohr = np.asarray(self.coords_bohr, float).reshape(-1, 3)
        if len(self.symbols) != len(self.coords_bohr):
            raise ValueError("number of symbols and coordinates differ")
        if not np.all(np.isfinite(self.coords_bohr)):
            raise ValueError("non-finite coordinates")
        if self.multiplicity < 1:
            raise ValueError("multiplicity must be >= 1")
        if (self.nelectron - (self.multiplicity - 1)) % 2:
            raise ValueError(f"{self.nelectron} electrons cannot have multiplicity {self.multiplicity}")
        if self.nelectron < self.multiplicity - 1 or self.nelectron < 0:
            raise ValueError("charge/multiplicity impossible for this molecule")
        d = self.coords_bohr[:, None, :] - self.coords_bohr[None, :, :]
        r = np.sqrt((d ** 2).sum(-1)) + np.eye(len(self.symbols)) * 1e9
        if len(self.symbols) > 1 and r.min() < 0.1:
            raise ValueError(f"two atoms closer than 0.1 bohr ({r.min():.3g})")

    # ------------------------------------------------------------------ properties
    @property
    def natm(self):
        return len(self.symbols)

    @property
    def atomic_numbers(self):
        return [atomic_number(s) for s in self.symbols]

    @property
    def nelectron(self):
        return int(sum(self.atomic_numbers) - self.charge)

    @property
    def spin(self):
        """2S (PySCF convention)."""
        return self.multiplicity - 1

    @property
    def coords_angstrom(self):
        return self.coords_bohr * BOHR_IN_ANGSTROM

    def geometry_hash(self) -> str:
        """SHA-256 of symbols, coordinates rounded to 1e-8 bohr, charge and multiplicity."""
        payload = {"symbols": self.symbols, "coords_bohr": np.round(self.coords_bohr, 8).tolist(),
                   "charge": self.charge, "multiplicity": self.multiplicity,
                   "mass_numbers": {str(k): int(v) for k, v in sorted(self.mass_numbers.items(), key=str)}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def to_dict(self):
        return {"schema": "catrina-molecule-v1", "symbols": self.symbols, "coords_bohr": self.coords_bohr.tolist(),
                "charge": self.charge, "multiplicity": self.multiplicity,
                "mass_numbers": {str(k): int(v) for k, v in self.mass_numbers.items()},
                "title": self.title, "source": self.source, "geometry_sha256": self.geometry_hash()}

    def to_xyz(self) -> str:
        lines = [str(self.natm), f"{self.title} charge={self.charge} multiplicity={self.multiplicity}".strip()]
        for s, (x, y, z) in zip(self.symbols, self.coords_angstrom):
            lines.append(f"{s:<3s} {x:16.10f} {y:16.10f} {z:16.10f}")
        return "\n".join(lines) + "\n"

    def pyscf_atoms(self):
        """[(label, (x, y, z) in bohr)] with indexed labels for repeated elements (H, H^2, ...)."""
        counts, out = {}, []
        for s, c in zip(self.symbols, self.coords_bohr):
            counts[s] = counts.get(s, 0) + 1
            out.append((s if counts[s] == 1 else f"{s}^{counts[s]}", tuple(float(x) for x in c)))
        return out


# ------------------------------------------------------------------------- readers
def _atoms_from_lines(rows, unit="angstrom"):
    f = ANGSTROM_TO_BOHR if unit == "angstrom" else 1.0
    syms = [r[0] for r in rows]
    xyz = np.array([[float(v) for v in r[1:4]] for r in rows]) * f
    return syms, xyz


def read_xyz(text: str):
    lines = [ln for ln in text.splitlines()]
    try:
        n = int(lines[0].split()[0])
        comment = lines[1] if len(lines) > 1 else ""
        body = lines[2:2 + n]
    except (ValueError, IndexError):                 # plain "El x y z" list without header
        body = [ln for ln in lines if ln.strip()]
        n = len(body)
        comment = ""
    rows = [ln.split()[:4] for ln in body if ln.strip()]
    if len(rows) != n:
        raise ValueError(f"XYZ: {n} atoms declared, {len(rows)} found")
    syms, xyz = _atoms_from_lines(rows)
    meta = {}
    for tok in comment.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            meta[k.lower()] = v
    return syms, xyz, comment, meta


def read_mol(text: str):
    """MOL/SDF (first record); V2000 and V3000."""
    lines = text.splitlines()
    title = lines[0].strip() if lines else ""
    counts = lines[3] if len(lines) > 3 else ""
    rows, charges = [], {}
    if "V3000" in counts:
        inside = False
        for ln in lines[4:]:
            t = ln.strip()
            if t.startswith("M  V30 BEGIN ATOM"):
                inside = True
                continue
            if t.startswith("M  V30 END ATOM"):
                break
            if inside and t.startswith("M  V30"):
                p = t.split()
                rows.append([p[3], p[4], p[5], p[6]])
                for kv in p[8:]:
                    if kv.startswith("CHG="):
                        charges[len(rows) - 1] = int(kv[4:])
    else:
        nat = int(counts[0:3])
        for ln in lines[4:4 + nat]:
            rows.append([ln[31:34].strip(), ln[0:10], ln[10:20], ln[20:30]])
        for ln in lines[4 + nat:]:
            if ln.startswith("M  CHG"):
                p = ln.split()
                for i in range(int(p[2])):
                    charges[int(p[3 + 2 * i]) - 1] = int(p[4 + 2 * i])
            if ln.startswith("M  END"):
                break
    syms, xyz = _atoms_from_lines(rows)
    return syms, xyz, title, {"formal_charge": sum(charges.values())}


def read_pdb(text: str):
    rows = []
    for ln in text.splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            el = ln[76:78].strip() if len(ln) >= 78 else ""
            if not el:
                name = ln[12:16].strip()
                el = "".join(ch for ch in name if ch.isalpha())[:2]
                if el.lower() not in _symbols():
                    el = el[:1]
            rows.append([el, ln[30:38], ln[38:46], ln[46:54]])
    if not rows:
        raise ValueError("PDB: no ATOM/HETATM records")
    syms, xyz = _atoms_from_lines(rows)
    return syms, xyz, "", {}


def from_smiles(smiles: str, seed: int = 61453):
    """3D starting geometry from SMILES with RDKit (ETKDG + force-field clean-up)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"RDKit could not parse SMILES '{smiles}'")
    m = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(m, params) != 0:
        raise ValueError("RDKit could not embed a 3D structure")
    ff = "none"
    try:
        if AllChem.MMFFHasAllMoleculeParams(m):
            AllChem.MMFFOptimizeMolecule(m); ff = "MMFF94"
        else:
            AllChem.UFFOptimizeMolecule(m); ff = "UFF"
    except Exception as exc:                          # noqa: BLE001 - the ETKDG geometry stays, labelled as such
        ff = f"none (force-field cleanup failed: {type(exc).__name__})"
    conf = m.GetConformer()
    syms = [a.GetSymbol() for a in m.GetAtoms()]
    xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(m.GetNumAtoms())]) * ANGSTROM_TO_BOHR
    charge = Chem.GetFormalCharge(m)
    nrad = sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    return syms, xyz, smiles, {"formal_charge": charge, "radical_electrons": nrad, "force_field": ff, "seed": seed}


def load(path_or_smiles: str, charge: int | None = None, multiplicity: int | None = None,
         mass_numbers: dict | None = None) -> Molecule:
    """Read a structure file (.xyz, .mol, .sdf, .pdb), the file of another program (geometry, charge and
    multiplicity of a Gaussian .fchk/.log, GAMESS .log/.dat, ORCA .gbw/.out, Molden, .wfx/.wfn, inputs ...;
    see catrina.wavefunction_io) or a 'smiles:<SMILES>' string."""
    s = str(path_or_smiles)
    meta = {}
    if s.lower().startswith("smiles:"):
        syms, xyz, title, meta = from_smiles(s[7:])
        source = f"SMILES {s[7:]} (RDKit ETKDGv3 + {meta.get('force_field')}; starting geometry, not optimized)"
    else:
        from catrina import structure_formats as SF
        p = Path(s)
        ext = p.suffix.lower()
        if not p.exists() and (re.match(r"^[A-Za-z0-9_+-]+:", s) or re.search(r"\.(xyz|extxyz)@-?\d+$", s, re.I)):
            syms, xyz, title, meta = SF.read(s)                 # 'format:path' or 'traj.xyz@N'
            return _finish(syms, xyz, title, meta, s, charge, multiplicity, mass_numbers)
        if SF.detect(p):
            syms, xyz, title, meta = SF.read(str(p))
            text = p.read_bytes()
            return _finish(syms, xyz, title, meta, f"{p.name} (sha256 {hashlib.sha256(text).hexdigest()[:16]})",
                           charge, multiplicity, mass_numbers)
        if ext == ".cchk":                              # CATRINA checkpoint: geometry (optimized), charge, multiplicity
            from catrina import checkpoint
            m = checkpoint.molecule(p, charge, multiplicity)
            m.mass_numbers = dict(mass_numbers or {})
            return m
        reader = {".xyz": read_xyz, ".mol": read_mol, ".sdf": read_mol, ".sd": read_mol, ".pdb": read_pdb,
                  ".ent": read_pdb, ".pqr": read_pdb}.get(ext)
        if reader is None:
            # files of other programs: Gaussian, GAMESS, ORCA, Molden, AIM, outputs and inputs
            from catrina import wavefunction_io as W
            if not W.is_readable(p):
                try:                                            # ASE, then Open Babel
                    syms, xyz, title, meta = SF.read_any(str(p))
                    return _finish(syms, xyz, title, meta, f"{p.name} ({title})", charge, multiplicity,
                                   mass_numbers)
                except ValueError as exc:
                    raise ValueError(f"unsupported structure format '{ext}': {exc}. Native: xyz, mol, sdf, pdb, "
                                     "mol2, cube, smiles:, " + ", ".join(sorted(SF.EXTENSIONS)) + ", POSCAR/CONTCAR, "
                                     "geometry.in; files of other programs: "
                                     + W.ALL_FILTER.split("(", 1)[1].rstrip(")")) from None
            g = W.geometry(p)
            syms, xyz, title = list(g.symbols), np.asarray(g.coords, float), g.title
            meta = {k: v for k, v in (("charge", g.charge), ("multiplicity", g.multiplicity)) if v is not None}
            source = f"{g.source} (sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]})"
        else:
            text = p.read_text(encoding="utf-8", errors="replace")
            syms, xyz, title, meta = reader(text)
            source = f"{p.name} (sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]})"
    return _finish(syms, xyz, title, meta, source, charge, multiplicity, mass_numbers)


def _finish(syms, xyz, title, meta, source, charge, multiplicity, mass_numbers):
    meta = {k: v for k, v in (meta or {}).items() if v is not None}
    if charge is None:
        charge = int(meta.get("charge", meta.get("formal_charge", 0)))
    if multiplicity is None:
        multiplicity = int(meta.get("multiplicity", meta.get("mult", 0)) or 0)
        if not multiplicity:
            ne = sum(atomic_number(x) for x in syms) - charge
            multiplicity = int(meta.get("radical_electrons", ne % 2)) + 1
    return Molecule(syms, xyz, int(charge), int(multiplicity), dict(mass_numbers or {}), title=title, source=source)
