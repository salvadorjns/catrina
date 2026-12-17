"""Saving and re-opening plane maps and cube files.

A plane map is what the analysis engine returns for /api/plane: a plane frame (origin o, in-plane
orthonormal axes u and v, normal n = u × v, all in bohr), the grid coordinates x_i, y_j along u
and v, and one grid of values per property (atomic units).  Point (i, j) of the grid is the
point r_ij = o + x_i u + y_j v of space.

Formats written (all re-openable by CATRINA unless noted):
    *.cplane.npz   CATRINA plane file: every grid in double precision plus the frame and the
                   annotations (nuclei, critical points, bond paths near the plane).
    *.csv          one row per grid point: plane coordinates, Cartesian coordinates (bohr and Å)
                   and every property (spreadsheets, pandas, Origin).  Not re-opened.
    *.dat          gnuplot/pm3d blocks of one property (x y value, blank line between rows).
    *.cube         Gaussian cube file with one layer (n3 = 1) whose first two axes are the plane
                   axes: VMD, Avogadro, Multiwfn, AIMAll and CATRINA read it in its true place.
"""
from __future__ import annotations

import base64
import csv
import json
import time
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
           "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho "
           "Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm "
           "Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
UNITS = {"rho": "e bohr^-3", "laplacian": "e bohr^-5", "neg_laplacian": "e bohr^-5", "grad_norm": "e bohr^-4",
         "G": "Eh bohr^-3", "K": "Eh bohr^-3", "V": "Eh bohr^-3", "H": "Eh bohr^-3", "ELF": "1",
         "grad_u": "e bohr^-4", "grad_v": "e bohr^-4"}


def atomic_number(symbol: str) -> int:
    s = str(symbol).strip()
    s = s[:1].upper() + s[1:].lower()
    return SYMBOLS.index(s) if s in SYMBOLS else 0


def grids(data: dict) -> dict[str, np.ndarray]:
    """{property: 2D array (ny, nx)} in atomic units."""
    out = {}
    for k, g in (data.get("grids") or {}).items():
        if isinstance(g, np.ndarray):
            out[k] = np.asarray(g, float)
        else:
            out[k] = np.frombuffer(base64.b64decode(g["b64"]), np.float32).reshape(g["shape"]).astype(float)
    return out


def _b64(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a, np.float32)
    return {"b64": base64.b64encode(a.tobytes()).decode("ascii"), "shape": list(a.shape), "dtype": "float32"}


def frame(data: dict):
    o = np.asarray(data["origin_bohr"], float)
    u = np.asarray(data["u"], float)
    v = np.asarray(data["v"], float)
    n = np.asarray(data.get("normal") or np.cross(u, v), float)
    return o, u, v, n


def points(data: dict) -> np.ndarray:
    """Cartesian coordinates (bohr) of the grid points, shape (ny, nx, 3)."""
    o, u, v, _n = frame(data)
    x = np.asarray(data["x_bohr"], float)
    y = np.asarray(data["y_bohr"], float)
    X, Y = np.meshgrid(x, y)
    return o[None, None, :] + X[..., None] * u[None, None, :] + Y[..., None] * v[None, None, :]


# ---------------------------------------------------------------------------- writers
def save_npz(data: dict, path, molecule: str = "", atoms=None):
    """CATRINA plane file (*.cplane.npz)."""
    meta = {k: data.get(k) for k in ("definition", "spec", "origin_bohr", "u", "v", "normal", "anchors",
                                     "annotations", "units")}
    meta.update({"schema": "catrina-plane-v1", "molecule": molecule, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "atoms": atoms or [], "point_rule": "r_ij = origin + x_i u + y_j v (bohr); grids[j, i]"})
    G = grids(data)
    np.savez_compressed(path, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8),
                        x_bohr=np.asarray(data["x_bohr"], float), y_bohr=np.asarray(data["y_bohr"], float),
                        **{f"grid_{k}": v for k, v in G.items()})
    return Path(path)


def save_csv(data: dict, path):
    G = grids(data)
    keys = list(G)
    P = points(data)
    x = np.asarray(data["x_bohr"], float)
    y = np.asarray(data["y_bohr"], float)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["u_bohr", "v_bohr", "x_bohr", "y_bohr", "z_bohr", "x_angstrom", "y_angstrom", "z_angstrom"] +
                   [f"{k} ({UNITS.get(k, 'au')})" for k in keys])
        for j in range(len(y)):
            for i in range(len(x)):
                r = P[j, i]
                w.writerow([f"{x[i]:.8f}", f"{y[j]:.8f}", f"{r[0]:.8f}", f"{r[1]:.8f}", f"{r[2]:.8f}",
                            f"{r[0] * BOHR_A:.8f}", f"{r[1] * BOHR_A:.8f}", f"{r[2] * BOHR_A:.8f}"] +
                           [repr(float(G[k][j, i])) for k in keys])
    return Path(path)


def save_dat(data: dict, path, prop: str, angstrom=True):
    """gnuplot: splot 'file.dat' with pm3d (x and y in the plane, Å or bohr)."""
    Z = grids(data)[prop]
    s = BOHR_A if angstrom else 1.0
    x = np.asarray(data["x_bohr"], float) * s
    y = np.asarray(data["y_bohr"], float) * s
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# CATRINA plane map: {prop} ({UNITS.get(prop, 'au')}) on {data.get('definition', '')}\n")
        fh.write(f"# columns: u ({'angstrom' if angstrom else 'bohr'}), v, {prop}; one block per v\n")
        o, u, v, _n = frame(data)
        fh.write(f"# origin (bohr) {o.tolist()}  u {u.tolist()}  v {v.tolist()}\n")
        for j in range(len(y)):
            for i in range(len(x)):
                fh.write(f"{x[i]:.6f} {y[j]:.6f} {Z[j, i]:.10e}\n")
            fh.write("\n")
    return Path(path)


def save_cube(data: dict, path, prop: str, atoms, title: str = ""):
    """One-layer Gaussian cube of the plane.  ``atoms``: [(symbol, (x, y, z) bohr), ...]."""
    Z = grids(data)[prop]
    o, u, v, n = frame(data)
    x = np.asarray(data["x_bohr"], float)
    y = np.asarray(data["y_bohr"], float)
    dx = (x[-1] - x[0]) / max(len(x) - 1, 1)
    dy = (y[-1] - y[0]) / max(len(y) - 1, 1)
    corner = o + x[0] * u + y[0] * v
    # cube order: axis 1 outer, axis 3 inner; axis 1 = u (nx), axis 2 = v (ny), axis 3 = normal (1)
    with open(path, "w", encoding="ascii", errors="replace") as fh:
        fh.write(f"CATRINA plane map: {prop} ({UNITS.get(prop, 'au')}) {title}\n")
        fh.write(f"plane {data.get('definition', '')}; one layer; axes 1, 2 lie in the plane\n")
        fh.write(f"{len(atoms):5d} {corner[0]:12.6f} {corner[1]:12.6f} {corner[2]:12.6f}\n")
        for nn, vec in ((len(x), u * dx), (len(y), v * dy), (1, n * max(dx, dy))):
            fh.write(f"{nn:5d} {vec[0]:12.6f} {vec[1]:12.6f} {vec[2]:12.6f}\n")
        for sym, r in atoms:
            zz = atomic_number(sym)
            fh.write(f"{zz:5d} {float(zz):12.6f} {r[0]:12.6f} {r[1]:12.6f} {r[2]:12.6f}\n")
        for i in range(len(x)):                     # one line per (i, j): the inner axis has one point
            fh.write("".join(f" {val:12.5e}\n" for val in Z[:, i]))
    return Path(path)


# ---------------------------------------------------------------------------- readers
def load(path) -> dict:
    """A plane map (the /api/plane form) from *.cplane.npz or from a one-layer cube file."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        z = np.load(p, allow_pickle=False)
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        data = {k: meta.get(k) for k in ("definition", "spec", "origin_bohr", "u", "v", "normal", "anchors",
                                         "annotations", "units")}
        data["x_bohr"] = z["x_bohr"].tolist()
        data["y_bohr"] = z["y_bohr"].tolist()
        data["grids"] = {k[5:]: _b64(z[k]) for k in z.files if k.startswith("grid_")}
        data["molecule"] = meta.get("molecule", "")
        data["source_file"] = str(p)
        return data
    if p.suffix.lower() in (".cube", ".cub"):
        return plane_from_cube(p)
    raise ValueError(f"{p.name}: not a CATRINA plane file (.cplane.npz) or a cube file")


def read_cube(path):
    """(origin[3], axes[3x3] (rows: step vectors), values (n1, n2, n3), atoms [(Z, x, y, z)], title)."""
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        title = fh.readline().strip() + " " + fh.readline().strip()
        t = fh.readline().split()
        nat = int(t[0]); org = np.array([float(q) for q in t[1:4]])
        ns, axes = [], []
        for _ in range(3):
            t = fh.readline().split()
            ns.append(int(t[0])); axes.append([float(q) for q in t[1:4]])
        atoms = []
        for _ in range(abs(nat)):
            t = fh.readline().split()
            atoms.append((int(float(t[0])), float(t[2]), float(t[3]), float(t[4])))
        if nat < 0:
            fh.readline()
        vals = np.array(fh.read().split(), float)
    n = [abs(q) for q in ns]
    axes = np.asarray(axes, float)
    if any(q < 0 for q in ns):              # negative counts mean angstrom
        axes = axes / BOHR_A
        org = org / BOHR_A
    return org, axes, vals[: n[0] * n[1] * n[2]].reshape(n), atoms, title


def plane_from_cube(path) -> dict:
    """A plane map from a cube file with one layer along one axis (any of the three)."""
    org, axes, V, atoms, title = read_cube(path)
    flat = [k for k in range(3) if V.shape[k] == 1]
    if not flat:
        raise ValueError("This cube file is a 3D grid: open it under Isosurfaces, or cut a plane from it "
                         "with Contour maps.")
    k = flat[0]
    a, b = [q for q in range(3) if q != k]
    Z = np.moveaxis(V, (b, a), (0, 1)).reshape(V.shape[b], V.shape[a])      # rows along b, columns along a
    da, db = np.linalg.norm(axes[a]), np.linalg.norm(axes[b])
    u = axes[a] / da
    v_raw = axes[b] - (axes[b] @ u) * u
    v = v_raw / np.linalg.norm(v_raw)
    shear = abs(axes[b] @ u) / db
    if shear > 1e-6:
        raise ValueError("The two axes of this one-layer cube are not perpendicular.")
    prop = "rho"
    low = title.lower()
    for key in ("neg_laplacian", "laplacian", "grad_norm", "ELF", "rho", " G ", " K ", " V ", " H "):
        if key.lower() in low:
            prop = key.strip()
            break
    names = {Z_: s for Z_, s in enumerate(SYMBOLS)}
    return {"definition": f"plane of {Path(path).name}", "spec": "", "origin_bohr": org.tolist(),
            "u": u.tolist(), "v": v.tolist(), "normal": np.cross(u, v).tolist(),
            "x_bohr": (np.arange(V.shape[a]) * da).tolist(), "y_bohr": (np.arange(V.shape[b]) * db).tolist(),
            "grids": {prop: _b64(Z)}, "annotations": {}, "units": {prop: UNITS.get(prop, "au")},
            "atoms_cube": [(names.get(z_, "X"), (x_, y_, z2)) for z_, x_, y_, z2 in atoms],
            "source_file": str(path)}


def save_cube_csv(cube_path, csv_path):
    """x, y, z (bohr and Å) and the value of every point of a cube file."""
    org, axes, V, _atoms, _t = read_cube(cube_path)
    n1, n2, n3 = V.shape
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["x_bohr", "y_bohr", "z_bohr", "x_angstrom", "y_angstrom", "z_angstrom", "value"])
        for i in range(n1):
            for j in range(n2):
                base = org + i * axes[0] + j * axes[1]
                for k in range(n3):
                    r = base + k * axes[2]
                    w.writerow([f"{r[0]:.6f}", f"{r[1]:.6f}", f"{r[2]:.6f}", f"{r[0] * BOHR_A:.6f}",
                                f"{r[1] * BOHR_A:.6f}", f"{r[2] * BOHR_A:.6f}", repr(float(V[i, j, k]))])
    return Path(csv_path)


def save_cube_npz(cube_path, npz_path):
    org, axes, V, atoms, title = read_cube(cube_path)
    np.savez_compressed(npz_path, values=V, origin_bohr=org, axes_bohr=axes, atoms=np.asarray(atoms, float),
                        title=np.frombuffer(title.encode("utf-8"), np.uint8))
    return Path(npz_path)


# ---------------------------------------------------------------------------- texture for the 3D view
def texture(data: dict, prop: str | None = None, *, vector: str | None = None, vector_mode: str = "paths",
            max_px: int = 900, **kw):
    """The map drawn exactly as in the Plane maps tab, without axes, as an RGBA array (ny, nx, 4)
    whose pixel (0, 0) is the corner x_0, y_last (top-left as images go)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from catrina import plotting

    x = np.asarray(data["x_bohr"], float)
    y = np.asarray(data["y_bohr"], float)
    w_b, h_b = x[-1] - x[0], y[-1] - y[0]
    if w_b >= h_b:
        W, H = max_px, max(16, int(round(max_px * h_b / w_b)))
    else:
        H, W = max_px, max(16, int(round(max_px * w_b / h_b)))
    fig = Figure(figsize=(W / 100, H / 100), dpi=100)
    FigureCanvasAgg(fig)
    common = dict(show_atoms=False, label_atoms=False, show_cps=False, show_paths=False, title="", footnote=False)
    common.update(kw)
    if vector:
        plotting.draw_vector_map(fig, data, vector, vector_mode, **common)
    else:
        plotting.draw_plane_map(fig, data, prop, **common)
    ax = fig.axes[0]
    for other in fig.axes[1:]:
        other.remove()
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    for t in list(fig.texts):
        t.remove()
    ax.set_position([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_aspect("auto")
    ax.set_xlim(x[0] * BOHR_A, x[-1] * BOHR_A)
    ax.set_ylim(y[0] * BOHR_A, y[-1] * BOHR_A)
    fig.patch.set_facecolor("white")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    return img
