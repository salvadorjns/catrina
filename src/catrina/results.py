"""Reading the result folders written by the engine."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

BOHR_TO_ANGSTROM = 0.529177210903


def find_state_dirs(path: Path) -> list[Path]:
    """State folders (``qtaim_<state>``) below a results folder, or the folder itself."""
    path = Path(path)
    if (path / "molecular_graph.json").exists():
        return [path]
    out = sorted(p.parent for p in path.glob("qtaim_*/molecular_graph.json"))
    if not out:
        out = sorted(p.parent for p in path.glob("*/qtaim_*/molecular_graph.json"))
    return sorted(_drop_stale_states(out), key=_state_order)


def _drop_stale_states(dirs: list[Path]) -> list[Path]:
    """Correlated-state folders left by an earlier run are hidden: a folder with a correlation summary
    that is not listed in the newest ``correlated_states_index.json`` of its results folder is stale."""
    import json
    keep, index = [], {}
    for d in dirs:
        par = d.parent
        if par not in index:
            try:
                idx = json.loads((par / "correlated_states_index.json").read_text(encoding="utf-8"))
                index[par] = {s.get("state") for s in idx.get("states", [])}
            except Exception:
                index[par] = None
        st = d.name[6:] if d.name.startswith("qtaim_") else d.name
        listed = index[par]
        if listed is not None and st not in listed and (par / f"{st}_correlation_summary.json").exists():
            continue
        keep.append(d)
    return keep


def _state_order(d: Path):
    """DHF state first, then the other states grouped by method, ground before excited."""
    n = Path(d).name
    if n == "qtaim_x2c_projected_dhf":
        return (0, "", 0)
    import re
    m = re.match(r"qtaim_(.*?)(?:_ex(\d+)|_root(\d+))?$", n)
    base = m.group(1) if m else n
    k = int(m.group(2) or m.group(3) or 0) if m else 0
    two_c = ["x2c_x2c1e", "x2c_amfi", "x2c_x2camf", "x2c_amfx2c", "x2c_eamfx2c"]
    if base in two_c:                       # two-component Hamiltonians after the correlated states
        return (2, str(two_c.index(base)), k)
    return (1, base, k)


def state_label(state_dir: Path) -> str:
    """Human-readable description of a state folder: method, excitation energy, degeneracy."""
    import json
    d = Path(state_dir)
    n = d.name[6:] if d.name.startswith("qtaim_") else d.name
    if n == "x2c_projected_dhf":
        return "DHF (4c, decoupled)"
    summ = d.parent / f"{n}_correlation_summary.json"
    try:
        js = json.loads(summ.read_text(encoding="utf-8"))
        lab = js.get("method", n)
        ex = float(js.get("excitation_energy_eV") or 0.0)
        deg = int(js.get("degeneracy", 1))
        import re
        excited = bool(re.search(r"_(ex|root)\d+$", n))
        s = f"{lab}" + (f" excited, {ex:.3f} eV" if excited else " ground state")
        if deg > 1:
            s += f" (degeneracy {deg})"
        if js.get("route") and js.get("route") != "nopair4c":
            s += f" [{js['route']}]"
        return s
    except Exception:
        pass
    if n.startswith("x2c_") and (d.parent / f"{n}_density_contract.json").exists():
        names = {"x2c1e": "X2C-1e", "amfi": "X2C-1e + AMFI", "x2camf": "X2CAMF", "amfx2c": "amfX2C",
                 "eamfx2c": "eamfX2C"}
        return f"{names.get(n[4:], n[4:])} (2c Hamiltonian)"
    return n


def find_results_for_input(gbw: Path) -> list[Path]:
    gbw = Path(gbw)
    found = []
    imported = gbw.name.replace(".", "_") + "_imported"          # files of other programs (catrina.wavefunction_io)
    for d in sorted(gbw.parent.glob(f"{gbw.stem}_catrina_v*_artifacts")) + \
            sorted(gbw.parent.glob(f"{gbw.stem}_qtaim_v*_artifacts")) + \
            sorted(gbw.parent.glob(f"{imported}_catrina_v*_artifacts")):
        found += find_state_dirs(d)
    return found


@dataclass
class Results:
    state_dir: Path
    graph: dict = field(default_factory=dict)
    atoms_props: dict = field(default_factory=dict)        # label -> row (strings/floats)
    pairs: list = field(default_factory=list)              # rows of pair_DI.csv
    laplacian_cps: dict = field(default_factory=dict)      # label -> atom record
    cubes: list = field(default_factory=list)
    maps: list = field(default_factory=list)

    @property
    def name(self) -> str:
        ctx = self.graph.get("viewer_context", {}) or {}
        inp = ctx.get("input") or ""
        if inp:
            return Path(inp).stem
        return self.state_dir.parent.name.split("_catrina_v")[0].split("_qtaim_v")[0]

    @property
    def input_path(self) -> Path | None:
        ctx = self.graph.get("viewer_context", {}) or {}
        inp = ctx.get("input")
        if inp:
            p = Path(inp)
            if not p.is_absolute():
                p = self.state_dir.parent.parent / p
            if p.exists():
                return p
        cand = self.state_dir.parent.parent / f"{self.name}.gbw"
        return cand if cand.exists() else None

    @property
    def hamiltonian(self) -> str:
        return str((self.graph.get("viewer_context", {}) or {}).get("dhf_interaction") or "breit")

    @property
    def images_dir(self) -> Path:
        d = self.state_dir.parent / "images"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def nodes(self) -> list:
        return list(self.graph.get("nodes", []))

    @property
    def critical_points(self) -> list:
        return list(self.graph.get("critical_points", []))

    @property
    def bond_paths(self) -> list:
        return list(self.graph.get("bond_paths", []))

    @property
    def critical_rings(self) -> list:
        return list(self.graph.get("critical_rings", []))

    def summary_lines(self) -> list[str]:
        c = self.graph.get("counts", {}) or {}
        ph = (self.graph.get("poincare_hopf", {}) or {}).get("n-b+r-c")
        out = [f"{len(self.nodes)} atoms",
               "critical points: " + ", ".join(f"{k} {v}" for k, v in c.items() if v),
               f"Poincare-Hopf n-b+r-c = {ph}"]
        if self.atoms_props:
            out.append("atomic basins integrated")
        return out


def _num(x):
    if x == "":
        return None                  # empty CSV cell (e.g. a correlated-only column of a DHF state)
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def load_results(state_dir: Path) -> Results:
    state_dir = Path(state_dir)
    r = Results(state_dir)
    gj = state_dir / "molecular_graph.json"
    if gj.exists():
        r.graph = json.loads(gj.read_text(encoding="utf-8"))
    ap = state_dir / "atomic_properties.csv"
    if ap.exists():
        with open(ap, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                r.atoms_props[row.get("label", "")] = {k: _num(v) for k, v in row.items()}
    pd = state_dir / "pair_DI.csv"
    if pd.exists():
        with open(pd, newline="", encoding="utf-8") as fh:
            r.pairs = [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(fh)]
    lc = state_dir / "laplacian_cps" / "laplacian_cps.json"
    if lc.exists():
        try:
            r.laplacian_cps = json.loads(lc.read_text(encoding="utf-8")).get("atoms", {})
        except Exception:
            r.laplacian_cps = {}
    r.cubes = sorted((state_dir / "cubes").glob("*.cube")) if (state_dir / "cubes").exists() else []
    lm = state_dir / "laplacian_maps" / "laplacian_maps.json"
    if lm.exists():
        try:
            r.maps = json.loads(lm.read_text(encoding="utf-8")).get("maps", [])
        except Exception:
            r.maps = []
    return r


def read_cube(path):
    """(origin[3], axes[3x3], values[nx,ny,nz], atoms[(Z,x,y,z)]) of a Gaussian cube file, bohr."""
    import numpy as np
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        fh.readline(); fh.readline()
        t = fh.readline().split()
        nat = int(t[0]); org = np.array([float(x) for x in t[1:4]])
        ns, axes = [], []
        for _ in range(3):
            t = fh.readline().split()
            ns.append(int(t[0])); axes.append([float(x) for x in t[1:4]])
        atoms = []
        for _ in range(abs(nat)):
            t = fh.readline().split()
            atoms.append((int(t[0]), float(t[2]), float(t[3]), float(t[4])))
        if nat < 0:
            fh.readline()
        vals = np.array(fh.read().split(), float)
    n = [abs(x) for x in ns]
    return org, np.asarray(axes), vals.reshape(n), atoms
