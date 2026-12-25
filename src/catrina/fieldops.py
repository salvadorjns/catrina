"""Operations on plane maps and cube files, as in ParaView's Calculator and Integrate Variables filters.

Planes are CATRINA plane maps (catrina.planeio: *.cplane.npz, one-layer cubes); volumes are Gaussian cube files.
Everything here works on any property CATRINA writes on planes or cubes (density, Laplacian, ELF, kinetic
energy densities, ESP, current density components, ...).

    arithmetic     result = expression of several maps on the same grid: + - * / **, abs, sqrt, exp, log, log10,
                   sin, cos, minimum, maximum, where; e.g. "rho_AB - rho_A - rho_B" (deformation densities),
                   "sqrt(J_u**2 + J_v**2)", "A / B"
    integrals      int f dS over the plane (or over a region: |f| > threshold, positive or negative part, a
                   rectangle or a disc), int f dV over a cube (all, positive, negative, above an isovalue)
    flux           int J.n dS of a vector map through the plane (current strength, in nA/T for current densities)
    statistics     min, max, mean, RMS, positive/negative areas
    export         VTK (ParaView, VisIt: legacy structured grid / structured points with scalars and vectors),
                   CSV, cube, NumPy

Command line (catrina-field):

    catrina-field calc "A - B" A=ab.cube B=a.cube -o deformation.cube
    catrina-field calc "J_n" P=benzene_rhf_current.cplane.npz -o jn.cplane.npz
    catrina-field integrate benzene_rhf_current.cplane.npz --prop J_n [--positive|--negative] [--above 1e-3]
    catrina-field integrate rho.cube [--positive] [--above 0.001]
    catrina-field flux benzene_rhf_current.cplane.npz             # J_n through the plane, nA/T
    catrina-field stats rho.cube
    catrina-field convert benzene_rhf_current.cplane.npz --to vtk|vts|csv|cube|dat|npz [--prop J_abs]
    catrina-field convert rho.cube --to vti|dx|xsf|vtk|csv|npz

Properties straight from a wave-function file of any program (WFX, WFN, Molden, fchk, gbw, ...; as AIMAll
starts from the WFX; catrina.wfn_fields):

    catrina-field plane water.wfx --plane atoms:1,2,3 --props rho,lap,elf,H --points 151 --formats npz,vtk,csv
    catrina-field cube water.molden --props rho,elf,esp,mo:homo --spacing 0.15 --formats cube,vti,dx,xsf
    catrina-field points water.fchk --at "0,0,0.5;0,0.7,0.6" --props rho,lap,G,V,H     # values at points (A)
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
CURRENT_AU_TO_NA_PER_T = 6.623618237510e-3 / 2.35051756758e5 * 1e9


# ------------------------------------------------------------------------------------------------ safe expressions
_FUNCS = {"abs": np.abs, "sqrt": np.sqrt, "exp": np.exp, "log": np.log, "log10": np.log10, "sin": np.sin,
          "cos": np.cos, "tanh": np.tanh, "minimum": np.minimum, "maximum": np.maximum, "where": np.where,
          "sign": np.sign, "clip": np.clip}
_CONST = {"pi": math.pi, "e": math.e, "bohr": BOHR_A}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.Add, ast.Sub,
            ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Compare, ast.Gt, ast.Lt, ast.GtE, ast.LtE, ast.Mod)


def evaluate(expr: str, variables: dict):
    """Evaluate an arithmetic expression of arrays (no attribute access, no imports: only the operators and the
    functions listed in the module docstring)."""
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"not allowed in an expression: {type(node).__name__}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise ValueError("only these functions: " + ", ".join(sorted(_FUNCS)))
        if isinstance(node, ast.Name) and node.id not in variables and node.id not in _FUNCS and node.id not in _CONST:
            raise ValueError(f"unknown name {node.id!r}; known: {', '.join(sorted(variables))}")
    return eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {**_FUNCS, **_CONST, **variables})


# ------------------------------------------------------------------------------------------------ planes
def _plane_grids(pm):
    from catrina import planeio
    return planeio.grids(pm) if any(not isinstance(v, np.ndarray) for v in pm["grids"].values()) else \
        {k: np.asarray(v, float) for k, v in pm["grids"].items()}


def _weights_2d(x, y):
    wx = np.gradient(np.asarray(x, float)) if len(x) > 1 else np.ones(1)
    wy = np.gradient(np.asarray(y, float)) if len(y) > 1 else np.ones(1)
    # trapezoid: half weights on the edges
    tx = np.full(len(x), 1.0); ty = np.full(len(y), 1.0)
    if len(x) > 1:
        dx = np.diff(x); tx = np.concatenate([[dx[0] / 2], (dx[:-1] + dx[1:]) / 2, [dx[-1] / 2]])
    if len(y) > 1:
        dy = np.diff(y); ty = np.concatenate([[dy[0] / 2], (dy[:-1] + dy[1:]) / 2, [dy[-1] / 2]])
    return np.outer(ty, tx)                        # grids are [j (y), i (x)]


def region_mask(pm, values=None, positive=False, negative=False, above=None, rect=None, disc=None):
    """Boolean mask on the plane grid: positive/negative part, |value| above a threshold, a rectangle
    (u0,u1,v0,v1 in bohr) or a disc (u,v,radius in bohr)."""
    x, y = np.asarray(pm["x_bohr"], float), np.asarray(pm["y_bohr"], float)
    X, Y = np.meshgrid(x, y)
    m = np.ones_like(X, bool)
    if values is not None:
        if positive:
            m &= values > 0
        if negative:
            m &= values < 0
        if above is not None:
            m &= np.abs(values) > above
    if rect is not None:
        u0, u1, v0, v1 = rect
        m &= (X >= u0) & (X <= u1) & (Y >= v0) & (Y <= v1)
    if disc is not None:
        u, v, rr = disc
        m &= (X - u) ** 2 + (Y - v) ** 2 <= rr * rr
    return m


def integrate_plane(pm, prop, **region):
    """int f dS (bohr^2 x the unit of f) over the plane or a region of it (see region_mask)."""
    G = _plane_grids(pm)
    f = G[prop]
    W = _weights_2d(pm["x_bohr"], pm["y_bohr"])
    m = region_mask(pm, f, **region)
    return float((f * W * m).sum())


def plane_stats(pm, prop):
    G = _plane_grids(pm)
    f = G[prop]
    W = _weights_2d(pm["x_bohr"], pm["y_bohr"])
    A = W.sum()
    return {"min": float(f.min()), "max": float(f.max()), "mean": float((f * W).sum() / A),
            "rms": float(math.sqrt((f * f * W).sum() / A)), "integral": float((f * W).sum()),
            "integral_positive": float((np.where(f > 0, f, 0) * W).sum()),
            "integral_negative": float((np.where(f < 0, f, 0) * W).sum()),
            "area": float(A), "area_positive": float((W * (f > 0)).sum()), "area_negative": float((W * (f < 0)).sum())}


def plane_calc(expr, planes: dict, name="result"):
    """A new plane map whose grid ``name`` is the expression of grids of the given maps. Variables: the map name
    (its first grid) and map_grid (e.g. P_J_u). All maps must share the grid (same frame and points)."""
    first = next(iter(planes.values()))
    shape = (len(first["y_bohr"]), len(first["x_bohr"]))
    var = {}
    for nm, pm in planes.items():
        if np.abs(np.asarray(pm["origin_bohr"]) - np.asarray(first["origin_bohr"])).max() > 1e-6 or \
                (len(pm["y_bohr"]), len(pm["x_bohr"])) != shape or \
                np.abs(np.asarray(pm["u"]) - np.asarray(first["u"])).max() > 1e-8:
            raise ValueError(f"{nm}: not the same plane grid as the first map")
        G = _plane_grids(pm)
        var[nm] = next(iter(G.values()))
        for k, g in G.items():
            var[f"{nm}_{k}"] = g
            var.setdefault(k, g)
    out = dict(first)
    out["grids"] = {name: np.asarray(evaluate(expr, var), float)}
    out["definition"] = f"{name} = {expr}"
    out["units"] = {name: "au"}
    return out


def save_plane_vtk(pm, path, vectors=None, atoms=None):
    """Legacy VTK STRUCTURED_GRID of the plane (points in bohr) with every grid as a scalar field and, if
    ``vectors`` names three grids (components along u, v, n), the 3D vector field: ParaView, VisIt, Mayavi."""
    G = _plane_grids(pm)
    o = np.asarray(pm["origin_bohr"], float)
    u, v = np.asarray(pm["u"], float), np.asarray(pm["v"], float)
    n = np.asarray(pm.get("normal") or np.cross(u, v), float)
    x, y = np.asarray(pm["x_bohr"], float), np.asarray(pm["y_bohr"], float)
    X, Y = np.meshgrid(x, y)
    P = o[None, None, :] + X[..., None] * u + Y[..., None] * v
    nx, ny = len(x), len(y)
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 3.0\nCATRINA plane map (bohr): " + str(pm.get("definition", ""))[:200] + "\n")
        fh.write(f"ASCII\nDATASET STRUCTURED_GRID\nDIMENSIONS {nx} {ny} 1\nPOINTS {nx * ny} double\n")
        for p in P.reshape(-1, 3):
            fh.write(f"{p[0]:.8e} {p[1]:.8e} {p[2]:.8e}\n")
        fh.write(f"POINT_DATA {nx * ny}\n")
        for k, g in G.items():
            fh.write(f"SCALARS {k} double 1\nLOOKUP_TABLE default\n")
            fh.write("\n".join(f"{val:.8e}" for val in np.asarray(g, float).reshape(-1)) + "\n")
        if vectors:
            a, b, c = (np.asarray(G[k], float).reshape(-1) for k in vectors)
            V = a[:, None] * u + b[:, None] * v + c[:, None] * n
            fh.write("VECTORS J double\n")
            for w in V:
                fh.write(f"{w[0]:.8e} {w[1]:.8e} {w[2]:.8e}\n")
    if atoms:
        save_atoms_vtk(atoms, str(path)[:-4] + "_atoms.vtk")
    return Path(path)


def save_atoms_vtk(atoms, path):
    """The nuclei as VTK points with their atomic numbers (glyph them in ParaView)."""
    from catrina.planeio import atomic_number
    with open(path, "w") as fh:
        fh.write(f"# vtk DataFile Version 3.0\nCATRINA nuclei (bohr)\nASCII\nDATASET POLYDATA\nPOINTS {len(atoms)} double\n")
        for _s, r in atoms:
            fh.write(f"{r[0]:.8e} {r[1]:.8e} {r[2]:.8e}\n")
        fh.write(f"VERTICES {len(atoms)} {2 * len(atoms)}\n" + "".join(f"1 {k}\n" for k in range(len(atoms))))
        fh.write(f"POINT_DATA {len(atoms)}\nSCALARS Z int 1\nLOOKUP_TABLE default\n")
        fh.write("\n".join(str(atomic_number(s)) for s, _ in atoms) + "\n")
    return Path(path)


# ------------------------------------------------------------------------------------------------ cubes
def write_cube(path, origin, axes, values, atoms, title=""):
    """Gaussian cube (bohr). atoms: [(symbol, (x, y, z)), ...] or [(Z, x, y, z), ...]."""
    from catrina.planeio import atomic_number
    V = np.asarray(values, float)
    n1, n2, n3 = V.shape
    with open(path, "w") as fh:
        fh.write(f"CATRINA {title}\nouter loop axis 1, inner loop axis 3\n")
        fh.write(f"{len(atoms):5d} {origin[0]:12.6f} {origin[1]:12.6f} {origin[2]:12.6f}\n")
        for nn, a in zip((n1, n2, n3), axes):
            fh.write(f"{nn:5d} {a[0]:12.6f} {a[1]:12.6f} {a[2]:12.6f}\n")
        for at in atoms:
            if isinstance(at[0], str):
                z, r = atomic_number(at[0]), at[1]
            elif len(at) == 2:                                      # (Z, (x, y, z))
                z, r = int(at[0]), at[1]
            else:
                z, r = int(at[0]), at[1:4]
            r = [float(q) for q in np.ravel(r)]
            fh.write(f"{z:5d} {float(z):12.6f} {r[0]:12.6f} {r[1]:12.6f} {r[2]:12.6f}\n")
        for i in range(n1):
            for j in range(n2):
                row = V[i, j]
                fh.write("".join(f" {val:12.5e}" + ("\n" if (k + 1) % 6 == 0 else "") for k, val in enumerate(row)))
                if n3 % 6:
                    fh.write("\n")
    return Path(path)


def save_cube_vtk(path, origin, axes, values, name="value", vectors=None):
    """VTK STRUCTURED_POINTS of a cube (orthogonal axes) with a scalar field and optionally a vector field
    (values (n1, n2, n3, 3))."""
    V = np.asarray(values, float)
    n = V.shape[:3]
    sp = [float(np.linalg.norm(a)) for a in axes]
    with open(path, "w") as fh:
        fh.write(f"# vtk DataFile Version 3.0\nCATRINA {name} (bohr)\nASCII\nDATASET STRUCTURED_POINTS\n")
        fh.write(f"DIMENSIONS {n[0]} {n[1]} {n[2]}\nORIGIN {origin[0]:.8e} {origin[1]:.8e} {origin[2]:.8e}\n")
        fh.write(f"SPACING {sp[0]:.8e} {sp[1]:.8e} {sp[2]:.8e}\nPOINT_DATA {n[0] * n[1] * n[2]}\n")
        order = (2, 1, 0)                          # VTK: x fastest
        if V.ndim == 3:
            fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
            fh.write("\n".join(f"{q:.8e}" for q in np.transpose(V, order).reshape(-1)) + "\n")
        if vectors is not None:
            W = np.transpose(np.asarray(vectors, float), (2, 1, 0, 3)).reshape(-1, 3)
            fh.write(f"SCALARS {name}_norm double 1\nLOOKUP_TABLE default\n")
            fh.write("\n".join(f"{q:.8e}" for q in np.linalg.norm(W, axis=1)) + "\n")
            fh.write(f"VECTORS {name} double\n")
            fh.write("".join(f"{w[0]:.8e} {w[1]:.8e} {w[2]:.8e}\n" for w in W))
    return Path(path)


def save_vector_cube(stem, origin, axes, Jg, atoms, title=""):
    """Cube files of the three components and the modulus of a vector field, plus one VTK file with the vectors."""
    files = []
    for k, c in enumerate("xyz"):
        files.append(str(write_cube(f"{stem}_J{c}.cube", origin, axes, Jg[..., k], atoms, f"{title} J{c}")))
    files.append(str(write_cube(f"{stem}_Jabs.cube", origin, axes, np.linalg.norm(Jg, axis=-1), atoms, f"{title} |J|")))
    files.append(str(save_cube_vtk(f"{stem}_J.vtk", origin, axes, None if False else np.linalg.norm(Jg, axis=-1),
                                   name="J", vectors=Jg)))
    return files


def read_cube(path):
    from catrina.planeio import read_cube as rc
    return rc(path)


def cube_weights(axes):
    return abs(float(np.linalg.det(np.asarray(axes, float))))


def integrate_cube(path_or_values, axes=None, positive=False, negative=False, above=None):
    """int f dV over the cube (rectangle rule: the cube's points are a uniform grid)."""
    if isinstance(path_or_values, (str, Path)):
        _o, axes, V, _a, _t = read_cube(path_or_values)
    else:
        V = np.asarray(path_or_values, float)
    m = np.ones_like(V, bool)
    if positive:
        m &= V > 0
    if negative:
        m &= V < 0
    if above is not None:
        m &= np.abs(V) > above
    return float((V * m).sum() * cube_weights(axes))


def cube_stats(path):
    _o, axes, V, _a, _t = read_cube(path)
    dv = cube_weights(axes)
    return {"min": float(V.min()), "max": float(V.max()), "integral": float(V.sum() * dv),
            "integral_positive": float(np.where(V > 0, V, 0).sum() * dv),
            "integral_negative": float(np.where(V < 0, V, 0).sum() * dv),
            "volume": float(V.size * dv), "points": list(V.shape)}


def cube_calc(expr, cubes: dict, out_path, title=""):
    """Arithmetic of cube files on the same grid; writes the result cube."""
    first = None
    var = {}
    for nm, p in cubes.items():
        o, axes, V, atoms, _t = read_cube(p)
        if first is None:
            first = (o, axes, V.shape, atoms)
        elif V.shape != first[2] or np.abs(o - first[0]).max() > 1e-5 or np.abs(axes - first[1]).max() > 1e-6:
            raise ValueError(f"{nm}: not the same grid as the first cube")
        var[nm] = V
    R = np.asarray(evaluate(expr, var), float)
    return write_cube(out_path, first[0], first[1], R, first[3], title or expr)


# ------------------------------------------------------------------------------------------------ command line
def _load_any(p):
    from catrina import planeio
    p = Path(p)
    if p.suffix.lower() in (".cube", ".cub"):
        o, axes, V, atoms, t = read_cube(p)
        if 1 in V.shape:
            return "plane", planeio.plane_from_cube(p)
        return "cube", p
    return "plane", planeio.load(p)


def _sym(z):
    from pyscf.data import elements
    return elements.ELEMENTS[int(z)]


def _render(paths):
    """catrina-field render FILES: the images of plane maps and cubes written before (no recomputation)."""
    from pathlib import Path as _P
    from pyscf.data.elements import ELEMENTS
    from catrina import field_images as FI
    n = 0
    for p in paths:
        p = _P(p)
        try:
            if p.name.endswith(".cplane.npz"):
                z = np.load(p, allow_pickle=False)
                meta = json.loads(bytes(z["meta"]).decode("utf-8"))
                pm = {k: meta.get(k) for k in ("spec", "origin_bohr", "u", "v", "normal")}
                pm["x_bohr"], pm["y_bohr"] = z["x_bohr"].tolist(), z["y_bohr"].tolist()
                pm["grids"] = {k[5:]: np.asarray(z[k]) for k in z.files if k.startswith("grid_")}
                atoms = [(s_, tuple(r)) for s_, r in meta.get("atoms", [])]
                out = FI.plane_images(str(p)[:-len(".cplane.npz")], pm, atoms)
            elif p.suffix.lower() in (".cube", ".cub"):
                o, axes, V, at, _t = read_cube(p)
                atoms = [(ELEMENTS[int(round(q[0]))], tuple(q[1:4])) for q in at]
                # <stem>_grid_<prop>.cube (catrina-field cube): the image is <stem>_grid_<prop>_3d.png
                stem_, _, nm = p.stem.rpartition("_grid_") if "_grid_" in p.stem else ("", "", p.stem)
                stem_ = str(p.parent / ((stem_ + "_grid") if stem_ else ""))
                fields = {nm: V}
                if nm == "sl2rho":
                    r = p.with_name(p.name.replace("_sl2rho", "_rdg"))
                    if r.exists():
                        fields["rdg"] = read_cube(r)[2]
                out = FI.volume_images(stem_ if stem_ != str(p.parent / "") else str(p.parent / "cube"), o, axes,
                                       fields, atoms)
                out = [x for x in out if x.endswith(f"_{nm}_3d.png")]
            else:
                print(f"{p}: not a .cplane.npz or a cube file, skipped")
                continue
        except Exception as exc:
            print(f"{p}: no image ({type(exc).__name__}: {exc})")
            continue
        for x in out:
            print(f"wrote {x}")
            n += 1
    print(f"{n} images")
    return 0


def _render_blender(paths, res="4k", samples=None):
    """catrina-field render --engine blender FILES: ray-traced isosurfaces of cube files written before; the
    cubes of one catrina-field run (<stem>_grid_<prop>.cube) go to one Blender process."""
    from pathlib import Path as _P
    from pyscf.data.elements import ELEMENTS
    from catrina import render as RND
    from catrina.render import scenes as RS
    if RND.find_blender() is None:
        print("Blender was not found (catrina-render check): the images are drawn with matplotlib instead")
        return _render([str(p) for p in paths if not _P(p).is_dir()] +
                       [str(x) for p in paths if _P(p).is_dir() for x in sorted(_P(p).glob("*_grid_*.cube"))
                        if not x.name.endswith("_rdg.cube")])
    groups = {}
    planes = []
    exp = []
    for p in paths:
        p = _P(p)
        if p.is_dir():                                   # a folder: every cube of catrina-field cube in it
            exp += sorted(x for x in p.glob("*_grid_*.cube"))
        else:
            exp.append(p)
    for p in exp:
        p = _P(p)
        if p.name.endswith(".cplane.npz"):
            planes.append(str(p))
            continue
        if p.suffix.lower() not in (".cube", ".cub"):
            print(f"{p}: not a cube file, skipped")
            continue
        stem_, _, nm = p.stem.rpartition("_grid_") if "_grid_" in p.stem else (p.stem, "", p.stem)
        key = str(p.parent / ((stem_ + "_grid") if "_grid_" in p.stem else stem_))
        groups.setdefault(key, {})[nm] = p
    n = 0
    for key, cubes in groups.items():
        fields, o = {}, None
        for nm, p in cubes.items():
            o_, axes, V, at, _t = read_cube(p)
            if o is None:
                o, ax0, atoms = o_, axes, [(ELEMENTS[int(round(q[0]))], tuple(q[1:4])) for q in at]
            elif V.shape != next(iter(fields.values())).shape:
                print(f"{p}: another grid than the other cubes of {key}, skipped")
                continue
            fields[nm] = V
        if "sl2rho" in fields and "rdg" not in fields:
            r = _P(str(cubes["sl2rho"]).replace("_sl2rho", "_rdg"))
            if r.exists():
                fields["rdg"] = read_cube(r)[2]
        try:
            got, _leg = RS.render_volumes(key, o, ax0, fields, atoms, resolution=res, samples=samples)
        except Exception as exc:
            print(f"{key}: no Blender images ({type(exc).__name__}: {exc})")
            continue
        for x in got:
            print(f"wrote {x}")
            n += 1
    if planes:
        _render(planes)
    print(f"{n} Blender images")
    return 0


def _from_wavefunction(a, WF):
    """catrina-field plane | cube | points FILE: properties of the density of a wave-function file."""
    f = WF.WaveFunctionField.from_file(a.wavefunction, density=a.density)
    props = [p.strip() for p in a.props.split(",") if p.strip()]
    for p in props:
        if p not in WF.PROPS and not p.startswith("mo"):
            raise SystemExit(f"unknown property {p!r}; known: {', '.join(WF.PROPS)}, mo:N")
    keep = []
    for p in props:                                  # orbitals beyond the basis (lumo+5 of a small one): skipped
        if p.startswith("mo"):
            try:
                f._mo_index(p)
            except (ValueError, IndexError) as exc:
                print(f"  {p}: skipped ({exc})")
                continue
        keep.append(p)
    props = keep
    if not props:
        raise SystemExit("no property left to compute")
    print(f"{f.source}: {f.mol.natm} atoms, {f.mol.nao_nr()} basis functions"
          f"{' (Cartesian)' if f.mol.cart else ''}, {f.nelectron:.4f} electrons"
          f"{', unrestricted' if f.unrestricted else ''}")
    stem = a.out if getattr(a, "out", None) else str(Path(a.wavefunction).with_suffix(""))
    if a.cmd == "points":
        if Path(a.at).is_file():
            P = np.loadtxt(a.at, ndmin=2)[:, -3:]
        else:
            P = np.array([[float(q) for q in t.split(",")] for t in a.at.split(";") if t.strip()])
        vals = f.evaluate(P / BOHR_A, props)
        rows = [{"point_angstrom": P[i].tolist(), **{k: float(v[i]) for k, v in vals.items()}} for i in range(len(P))]
        for r in rows:
            print("  ".join(f"{k} {v:.6e}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
        if a.json:
            Path(a.json).write_text(json.dumps({"source": f.source, "units": {k: WF.UNITS.get(k, "au") for k in props},
                                                "points": rows}, indent=1))
        return 0
    if a.cmd == "plane":
        rect = [float(t) for t in a.rect.split(",")] if a.rect else None
        pm = f.plane(a.plane, props, size=a.size, points=a.points, height=a.height, rect=rect)
        files = WF.save_plane(f"{stem}_plane", pm, f.atoms(), [t.strip() for t in a.formats.split(",") if t.strip()])
        for k, g in pm["grids"].items():
            print(f"  {k:8s} min {np.min(g): .5e}  max {np.max(g): .5e}  ({WF.UNITS.get(k, 'au')})")
    else:
        npts = [int(t) for t in a.npoints.split(",")] if a.npoints else None
        o, axes, fields = f.cube(props, spacing=a.spacing, margin=a.margin, points=npts)
        files = WF.save_volume(f"{stem}_grid", o, axes, fields, f.atoms(),
                               [t.strip() for t in a.formats.split(",") if t.strip()],
                               render={"resolution": a.render_resolution, "samples": a.render_samples,
                                       "background": a.render_background})
        dv = abs(np.linalg.det(axes))
        for k, g in fields.items():
            extra = f"  integral {g.sum() * dv:.5f}" if k in ("rho", "spin") else ""
            print(f"  {k:8s} min {np.min(g): .5e}  max {np.max(g): .5e}{extra}  ({WF.UNITS.get(k, 'au')})")
    for p_ in files:
        print(f"wrote {p_}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-field", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calc", help="arithmetic of maps or cubes on the same grid")
    c.add_argument("expr"); c.add_argument("vars", nargs="+", metavar="NAME=FILE"); c.add_argument("-o", "--out", required=True)
    for nm in ("integrate", "stats"):
        q = sub.add_parser(nm)
        q.add_argument("file"); q.add_argument("--prop", default=None)
        q.add_argument("--positive", action="store_true"); q.add_argument("--negative", action="store_true")
        q.add_argument("--above", type=float, default=None)
        q.add_argument("--rect", default=None, help="u0,u1,v0,v1 (bohr, plane coordinates)")
        q.add_argument("--disc", default=None, help="u,v,radius (bohr)")
    f = sub.add_parser("flux", help="flux of a current-density plane (J_n) in nA/T")
    f.add_argument("file"); f.add_argument("--prop", default="J_n")
    f.add_argument("--positive", action="store_true"); f.add_argument("--negative", action="store_true")
    f.add_argument("--rect", default=None); f.add_argument("--disc", default=None)
    v = sub.add_parser("convert", help="export a plane map or a cube")
    v.add_argument("file"); v.add_argument("--to", choices=("vtk", "vts", "vti", "dx", "xsf", "csv", "cube", "npz", "dat"),
                                         required=True)
    v.add_argument("--prop", default=None); v.add_argument("-o", "--out", default=None)
    from catrina import wfn_fields as WF
    hp = "rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp,spin,mo:N|homo|lumo[+-k]|a:N|b:N"
    pl = sub.add_parser("plane", help="properties on a plane from a wave-function file (WFX, WFN, Molden, fchk, ...)")
    pl.add_argument("wavefunction"); pl.add_argument("--plane", default="",
                                                     help="atoms:i,j,k | points:x,y,z;x,y,z;x,y,z | vectors:o;a;b (A)")
    pl.add_argument("--props", default="rho,lap", help=hp)
    pl.add_argument("--size", type=float, default=None, help="half width (A); default: the molecule + 2.5 A")
    pl.add_argument("--rect", default=None, help="umin,umax,vmin,vmax (A, plane coordinates)")
    pl.add_argument("--points", type=int, default=101); pl.add_argument("--height", type=float, default=0.0,
                                                                         help="shift along the normal (A)")
    pl.add_argument("--formats", default="npz,csv,vtk", help=",".join(WF.PLANE_FORMATS) + " (png: one image per property)")
    pl.add_argument("-o", "--out", default=None, help="output stem")
    cu = sub.add_parser("cube", help="properties on a 3D grid from a wave-function file")
    cu.add_argument("wavefunction"); cu.add_argument("--props", default="rho", help=hp)
    cu.add_argument("--spacing", type=float, default=0.2, help="grid step (bohr)")
    cu.add_argument("--margin", type=float, default=4.0, help="space around the nuclei (bohr)")
    cu.add_argument("--npoints", default=None, metavar="N1,N2,N3", help="number of points (overrides --spacing)")
    cu.add_argument("--formats", default="cube,vti", help=",".join(WF.VOLUME_FORMATS) + " (png: isosurface images; "
                    "blender: ray-traced isosurfaces with the engine of ALEBRIJE, cite it)")
    for q in (cu,):
        q.add_argument("--render-resolution", default="4k", help="Blender images: 4k, fhd, qhd, hd or WxH")
        q.add_argument("--render-samples", type=int, default=None, help="Cycles samples of the Blender images")
        q.add_argument("--render-background", default="white", choices=["white", "black", "transparent"])
    cu.add_argument("-o", "--out", default=None, help="output stem")
    pt = sub.add_parser("points", help="properties at points from a wave-function file")
    pt.add_argument("wavefunction"); pt.add_argument("--at", required=True, help="x,y,z;x,y,z (A) or a file of x y z")
    pt.add_argument("--props", default="rho,grad,lap,G,K,V,H,elf", help=hp)
    pt.add_argument("--json", default=None)
    rd = sub.add_parser("render", help="PNG images of plane maps (*.cplane.npz) and cubes (*.cube) already written")
    rd.add_argument("files", nargs="+")
    rd.add_argument("--engine", default="matplotlib", choices=["matplotlib", "blender"],
                    help="blender: ray-traced isosurfaces of the cubes (ALEBRIJE engine; planes stay matplotlib)")
    rd.add_argument("--render-resolution", default="4k")
    rd.add_argument("--render-samples", type=int, default=None)
    for q in (pl, cu, pt):
        q.add_argument("--density", default="auto",
                       help="auto: a correlated density stored in the file (Gaussian fchk 'Total CC/MP2/CI "
                            "Density') if any, else the orbitals; 'orbitals'; or the name of a stored density (CC, "
                            "MP2, SCF, ...)")
    a = ap.parse_args(argv)
    from catrina import planeio
    if getattr(a, "out", None):
        from pathlib import Path as _P
        _P(a.out).parent.mkdir(parents=True, exist_ok=True)     # -o dir/stem: the folder is made
    if a.cmd in ("plane", "cube", "points"):
        return _from_wavefunction(a, WF)
    if a.cmd == "render":
        if a.engine == "blender":
            return _render_blender(a.files, a.render_resolution, a.render_samples)
        return _render(a.files)
    if a.cmd == "calc":
        files = dict(x.split("=", 1) for x in a.vars)
        kinds = {k: _load_any(p) for k, p in files.items()}
        if all(t == "cube" for t, _ in kinds.values()):
            print(cube_calc(a.expr, {k: p for k, (t, p) in kinds.items()}, a.out))
        elif all(t == "plane" for t, _ in kinds.values()):
            pm = plane_calc(a.expr, {k: d for k, (t, d) in kinds.items()})
            print(planeio.save_npz({**pm, "grids": {k: np.asarray(g) for k, g in pm["grids"].items()}}, a.out)
                  if a.out.endswith(".npz") else save_plane_vtk(pm, a.out) if a.out.endswith(".vtk")
                  else planeio.save_csv(pm, a.out))
        else:
            raise SystemExit("calc: all inputs must be planes, or all cubes")
        return 0
    kind, obj = _load_any(a.file)
    reg = {}
    if getattr(a, "rect", None):
        reg["rect"] = [float(t) for t in a.rect.split(",")]
    if getattr(a, "disc", None):
        reg["disc"] = [float(t) for t in a.disc.split(",")]
    if a.cmd in ("integrate", "stats", "flux"):
        if kind == "cube":
            out = cube_stats(obj) if a.cmd == "stats" else {"integral": integrate_cube(
                obj, positive=a.positive, negative=a.negative, above=a.above)}
        else:
            prop = a.prop or next(iter(obj["grids"]))
            if a.cmd == "stats":
                out = plane_stats(obj, prop)
            else:
                val = integrate_plane(obj, prop, positive=a.positive, negative=a.negative,
                                      above=getattr(a, "above", None), **reg)
                out = {"property": prop, "integral_bohr2": val}
                if a.cmd == "flux" or prop == "J_n":
                    out["current_nA_T"] = val * CURRENT_AU_TO_NA_PER_T
        print(json.dumps(out, indent=1))
        return 0
    if a.cmd == "convert":
        stem = a.out or str(Path(a.file).with_suffix("")).replace(".cplane", "")
        if kind == "cube":
            o, axes, V, atoms, t = read_cube(obj)
            if a.to == "vtk":
                print(save_cube_vtk(stem if stem.endswith(".vtk") else stem + ".vtk", o, axes, V))
            elif a.to == "csv":
                print(planeio.save_cube_csv(obj, stem if stem.endswith(".csv") else stem + ".csv"))
            elif a.to == "npz":
                print(planeio.save_cube_npz(obj, stem if stem.endswith(".npz") else stem + ".npz"))
            elif a.to in ("vti", "dx", "xsf"):
                from catrina import wfn_fields as WF2
                st = stem[:-len(a.to) - 1] if stem.endswith("." + a.to) else stem
                nm = (a.prop or "value")
                if a.to == "vti":
                    print(WF2.write_vti(st + ".vti", o, axes, {nm: V}))
                elif a.to == "dx":
                    print(WF2.write_dx(st + ".dx", o, axes, V, nm))
                else:
                    ats = [(int(t[0]), tuple(t[-3:])) for t in atoms] if len(atoms) else []
                    ats = [(_sym(z), r) for z, r in ats]
                    print(WF2.write_xsf(st + ".xsf", o, axes, {nm: V}, ats))
            else:
                raise SystemExit("a cube converts to vtk, vti, dx, xsf, csv or npz")
        else:
            prop = a.prop or next(iter(obj["grids"]))
            G = obj["grids"]
            vec = ("J_u", "J_v", "J_n") if all(k in G for k in ("J_u", "J_v", "J_n")) else None
            if a.to in ("vti", "dx", "xsf"):
                raise SystemExit("a plane converts to vtk, vts, csv, cube, dat or npz")
            from catrina import wfn_fields as WF2
            fn = {"vtk": lambda: save_plane_vtk(obj, stem + ".vtk", vectors=vec),
                  "vts": lambda: WF2.write_vts_plane(stem + ".vts", obj),
                  "csv": lambda: planeio.save_csv(obj, stem + ".csv"),
                  "dat": lambda: planeio.save_dat(obj, stem + ".dat", prop),
                  "cube": lambda: planeio.save_cube(obj, stem + ".cube", prop, obj.get("atoms_cube") or []),
                  "npz": lambda: planeio.save_npz(obj, stem + ".cplane.npz")}[a.to]
            print(fn())
        return 0
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
