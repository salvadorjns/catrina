# CATRINA engine, part p38_laplacian_contour_maps_in_a: LAPLACIAN CONTOUR MAPS IN A USER-DEFINED PLANE
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 51365-51874 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# =============================================================================
# LAPLACIAN CONTOUR MAPS IN A USER-DEFINED PLANE
# =============================================================================
#
# Map of lap rho of the partitioned (positive-energy 4c) density in a plane given by
#   atoms:A,B,C          three atoms (1-based numbers or labels such as C3) or CPs (BCP_0004)
#   points:x,y,z;x,y,z;x,y,z   three points in angstrom (append @bohr for bohr)
#   vectors:O;u;v        origin O (atom, CP or x,y,z) and two in-plane vectors
#   auto                 the plane chosen by --qtaim-plane auto
# The picture follows the usual style of Laplacian maps in the literature (e.g.
# Bader, Atoms in Molecules, 1990, ch. 7; J. Phys. Chem. A 2016, 120, 8450, Fig. 3):
# logarithmically spaced contours (negative solid = charge concentration, positive
# dashed = depletion), a diverging colour scale (red: concentration, blue: depletion),
# nuclei and the projected critical points of rho with their lap rho values.

_LAP_AU_TO_E_PER_A5 = 1.0 / CODATA2018_BOHR_IN_ANGSTROM ** 5     # 1 e/bohr^5 = 24.0985 e/A^5


def _qtaim_resolve_point_ref(tok, mol, records, unit_factor):
    """Position (bohr) and label of an atom number/label, CP id or x,y,z coordinates."""
    t = str(tok).strip()
    if not t:
        raise ValueError("empty point reference")
    if "," in t or " " in t.strip():
        xyz = [float(v) for v in re.split(r"[,\s]+", t.strip()) if v]
        if len(xyz) != 3:
            raise ValueError(f"point '{t}' needs three coordinates")
        return np.asarray(xyz, float) * unit_factor, f"({', '.join(f'{v:g}' for v in xyz)})"
    if re.fullmatch(r"\d+", t):
        a = int(t) - 1
        if not 0 <= a < mol.natm:
            raise ValueError(f"atom number {t} out of range 1..{mol.natm}")
        return np.asarray(mol.atom_coord(a), float), f"{mol.atom_pure_symbol(a)}{a + 1}"
    m = re.fullmatch(r"([A-Za-z]{1,3})(\d+)", t)
    if m and not t.upper().startswith(("BCP", "RCP", "CCP", "NCP", "NNA")):
        a = int(m.group(2)) - 1
        if not 0 <= a < mol.natm or mol.atom_pure_symbol(a).lower() != m.group(1).lower():
            raise ValueError(f"atom label {t}: atom {a + 1} is not {m.group(1)}")
        return np.asarray(mol.atom_coord(a), float), f"{mol.atom_pure_symbol(a)}{a + 1}"
    for r in (records or []):
        if str(r.get("cp_id", "")).upper() == t.upper():
            return np.asarray(r["position_bohr"], float), str(r["cp_id"])
    raise ValueError(f"unknown point reference '{t}' (atom number, atom label such as C3, CP id or x,y,z)")


def _qtaim_plane_from_spec(spec, mol, records, args):
    """Plane (origin, orthonormal u, v, normal), its definition and anchor points (bohr)."""
    s = str(spec).strip()
    unit = 1.0 / CODATA2018_BOHR_IN_ANGSTROM
    if s.lower().endswith("@bohr"):
        s = s[:-5]; unit = 1.0
    elif s.lower().endswith("@angstrom"):
        s = s[:-9]
    low = s.lower()
    if low in ("auto", ""):
        pl = _qtaim_viz_plane(mol, args, "auto")
        if pl is None:
            raise ValueError("no automatic plane")
        X = np.asarray(mol.atom_coords(), float)
        on = [i for i in range(mol.natm) if abs(float((X[i] - pl["origin"]) @ pl["normal"])) < 0.2]
        return {**pl, "anchors": [(f"{mol.atom_pure_symbol(i)}{i + 1}", X[i]) for i in on[:3]], "spec": "auto"}
    kind, _, body = s.partition(":")
    if not body:
        kind, body = "atoms", s
    kind = kind.strip().lower()
    if kind in ("atoms", "points", "three", "3"):
        toks = [t for t in re.split(r";|\|", body) if t.strip()] if (";" in body or "|" in body) else \
               [t for t in body.split(",") if t.strip()]
        if len(toks) == 2:
            # Two points (e.g. the two atoms of a dimer): the plane contains the line through
            # them; its second direction points to the nearest nucleus off that line, or, for a
            # linear molecule, along the Cartesian axis most nearly perpendicular to the line.
            P = [_qtaim_resolve_point_ref(t, mol, records, unit) for t in toks]
            a, b = P[0][0], P[1][0]
            u = b - a
            if np.linalg.norm(u) < 1e-8:
                raise ValueError("the two points coincide")
            u /= np.linalg.norm(u)
            X = np.asarray(mol.atom_coords(), float); mid = 0.5 * (a + b)
            off = [(float(np.linalg.norm(X[i] - mid)), i) for i in range(mol.natm)
                   if np.linalg.norm((X[i] - a) - ((X[i] - a) @ u) * u) > 0.1]
            if off:
                i = min(off)[1]
                t = (X[i] - a) - ((X[i] - a) @ u) * u
                second = f"towards {mol.atom_pure_symbol(i)}{i + 1}"
            else:
                k = int(np.argmin(np.abs(u)))
                t = np.eye(3)[k] - u[k] * u
                second = f"Cartesian {'xyz'[k]}"
            v = t / np.linalg.norm(t); w = np.cross(u, v)
            return {"origin": mid, "u": u, "v": v, "normal": w, "planar": True,
                    "definition": f"plane containing {P[0][1]}-{P[1][1]} (second direction: {second})",
                    "anchors": [(p[1], p[0]) for p in P], "spec": str(spec)}
        if len(toks) != 3:
            raise ValueError(f"plane '{spec}': two or three points are needed")
        P = [_qtaim_resolve_point_ref(t, mol, records, unit) for t in toks]
        a, b, c = (p[0] for p in P)
        u = b - a
        if np.linalg.norm(u) < 1e-8:
            raise ValueError("the first two points coincide")
        u /= np.linalg.norm(u)
        w = np.cross(u, c - a)
        if np.linalg.norm(w) < 1e-8 * max(1.0, np.linalg.norm(c - a)):
            raise ValueError("the three points are collinear")
        w /= np.linalg.norm(w); v = np.cross(w, u)
        return {"origin": (a + b + c) / 3.0, "u": u, "v": v, "normal": w, "planar": True,
                "definition": "plane through " + ", ".join(p[1] for p in P), "anchors": [(p[1], p[0]) for p in P],
                "spec": str(spec)}
    if kind in ("vectors", "vec", "origin"):
        toks = [t for t in re.split(r";|\|", body) if t.strip()]
        if len(toks) != 3:
            raise ValueError(f"plane '{spec}': origin;u;v expected")
        o, olab = _qtaim_resolve_point_ref(toks[0], mol, records, unit)
        u = np.asarray([float(x) for x in re.split(r"[,\s]+", toks[1].strip()) if x], float)
        v = np.asarray([float(x) for x in re.split(r"[,\s]+", toks[2].strip()) if x], float)
        if u.shape != (3,) or v.shape != (3,) or np.linalg.norm(u) < 1e-12:
            raise ValueError("the vectors need three components")
        u /= np.linalg.norm(u); v = v - (v @ u) * u
        if np.linalg.norm(v) < 1e-8:
            raise ValueError("the two vectors are parallel")
        v /= np.linalg.norm(v); w = np.cross(u, v)
        return {"origin": o, "u": u, "v": v, "normal": w, "planar": True,
                "definition": f"plane through {olab} spanned by u=({', '.join(f'{x:.3f}' for x in u)}), "
                              f"v=({', '.join(f'{x:.3f}' for x in v)})",
                "anchors": [(olab, o)], "spec": str(spec)}
    raise ValueError(f"unknown plane kind '{kind}' (atoms:, points:, vectors:, auto)")


def _qtaim_laplacian_map_compute(field, mol, records, pl, args, extent=None, ngrid=None):
    """lap rho and rho on the plane grid; returns the map data (bohr / atomic units)."""
    X = np.asarray(mol.atom_coords(), float)
    o, u, v, w = (np.asarray(pl[k], float) for k in ("origin", "u", "v", "normal"))
    near = np.abs((X - o) @ w) < 0.5 / CODATA2018_BOHR_IN_ANGSTROM
    pts2 = [np.array([(p - o) @ u, (p - o) @ v]) for _, p in pl.get("anchors", [])]
    pts2 += [np.array([(X[i] - o) @ u, (X[i] - o) @ v]) for i in np.flatnonzero(near)]
    if extent is None or str(extent).lower() == "auto":
        P2 = np.asarray(pts2) if pts2 else np.zeros((1, 2))
        margin = 2.0 / CODATA2018_BOHR_IN_ANGSTROM
        xmin, ymin = P2.min(axis=0) - margin; xmax, ymax = P2.max(axis=0) + margin
        half = max(xmax - xmin, ymax - ymin) / 2.0                    # square window
        cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
        xmin, xmax, ymin, ymax = cx - half, cx + half, cy - half, cy + half
    else:
        half = float(extent) / CODATA2018_BOHR_IN_ANGSTROM
        xmin, xmax, ymin, ymax = -half, half, -half, half
    n = int(ngrid or getattr(args, "laplacian_map_grid", 320))
    gx = np.linspace(xmin, xmax, n); gy = np.linspace(ymin, ymax, max(8, int(round(n * (ymax - ymin) / (xmax - xmin)))))
    GX, GY = np.meshgrid(gx, gy)
    P = o[None, :] + GX.reshape(-1, 1) * u[None, :] + GY.reshape(-1, 1) * v[None, :]
    t0 = time.perf_counter()
    rho, lap = _qtaim_eval_laplacian(field, P)
    return {"x_bohr": gx, "y_bohr": gy, "rho": np.asarray(rho, float).reshape(GX.shape),
            "lap": np.asarray(lap, float).reshape(GX.shape), "origin": o, "u": u, "v": v, "normal": w,
            "definition": pl["definition"], "spec": pl.get("spec", ""),
            "anchors": [(lab, np.asarray(p, float)) for lab, p in pl.get("anchors", [])],
            "eval_seconds": time.perf_counter() - t0, "points": int(len(P))}


def _qtaim_laplacian_map_annotations(mol, records, bond_paths, data, tol_A=0.25, rings=None):
    """Nuclei, CPs, bond paths and critical rings near the plane, projected (bohr, plane coordinates).

    A critical ring (``_qtaim_axial_critical_rings``) is marked where it crosses the plane; when the
    plane contains the axis, its ascent paths (the meridians of its bond surface) lie in the plane
    and are drawn like bond paths."""
    o, u, v, w = data["origin"], data["u"], data["v"], data["normal"]
    tol = tol_A / CODATA2018_BOHR_IN_ANGSTROM
    X = np.asarray(mol.atom_coords(), float)
    atoms = []
    for i in range(mol.natm):
        d = float((X[i] - o) @ w)
        if abs(d) < 1.2 / CODATA2018_BOHR_IN_ANGSTROM:
            atoms.append({"label": f"{mol.atom_pure_symbol(i)}{i + 1}", "Z": int(mol.atom_charge(i)),
                          "xy": [float((X[i] - o) @ u), float((X[i] - o) @ v)], "dist": d, "in_plane": abs(d) < tol})
    cps = []
    for r in records or []:
        if r.get("type") not in ("BCP", "RCP", "CCP", "NNA") and not str(r.get("cp_id", "")).startswith("NNA"):
            continue
        p = np.asarray(r["position_bohr"], float); d = float((p - o) @ w)
        if abs(d) < tol:
            cps.append({"id": r["cp_id"], "type": r["type"], "xy": [float((p - o) @ u), float((p - o) @ v)],
                        "dist": d, "laplacian": float(r.get("laplacian", np.nan)), "rho": float(r.get("rho", np.nan))})
    paths = []
    for bp in (bond_paths or {}).values():
        Q = np.asarray(bp.get("points_bohr", []), float).reshape(-1, 3)
        if len(Q) < 2:
            continue
        dd = np.abs((Q - o) @ w)
        if np.median(dd) < tol:
            paths.append({"xy": np.column_stack(((Q - o) @ u, (Q - o) @ v)).tolist(),
                          "dashed": bp.get("style") == "dashed"})
    ring_marks = []
    rr = rings if isinstance(rings, dict) else {}
    if rr.get("status") == "PASS" and rr.get("rings"):
        e = np.asarray(rr["axis"], float); e1 = np.asarray(rr["e1"], float); e2 = np.asarray(rr["e2"], float)
        c0 = np.asarray(rr["axis_origin_bohr"], float)
        for q in rr["rings"]:
            C = np.asarray(q["center_bohr"], float); R = float(q["radius_bohr"])
            a = float((C - o) @ w); b = R * float(e1 @ w); cc = R * float(e2 @ w); h = float(np.hypot(b, cc))
            if h < 1e-12:                                   # plane perpendicular to the axis
                if abs(a) < tol:
                    ph = np.linspace(0.0, 2.0 * np.pi, 97)
                    Q = C[None, :] + R * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
                    paths.append({"xy": np.column_stack(((Q - o) @ u, (Q - o) @ v)).tolist(), "dashed": False,
                                  "ring": True})
                    ring_marks.append({"id": q["id"], "xy": [float((Q[0] - o) @ u), float((Q[0] - o) @ v)],
                                       "laplacian": float(q["laplacian"]), "kind": q["kind"], "dist": a})
                continue
            if abs(a) > h:
                continue
            base, dphi = float(np.arctan2(cc, b)), float(np.arccos(np.clip(-a / h, -1.0, 1.0)))
            for phi in sorted({round(base + dphi, 12), round(base - dphi, 12)}):
                P = C + R * (np.cos(phi) * e1 + np.sin(phi) * e2)
                ring_marks.append({"id": q["id"], "xy": [float((P - o) @ u), float((P - o) @ v)],
                                   "laplacian": float(q["laplacian"]), "kind": q["kind"], "dist": 0.0})
                dirv = np.cos(phi) * e1 + np.sin(phi) * e2
                for t in q.get("ascent_paths_rz_bohr", []):
                    T = np.asarray(t, float)
                    Q = c0[None, :] + T[:, 1:2] * e[None, :] + T[:, 0:1] * dirv[None, :]
                    if np.median(np.abs((Q - o) @ w)) < tol:
                        paths.append({"xy": np.column_stack(((Q - o) @ u, (Q - o) @ v)).tolist(), "dashed": False})
    return {"atoms": atoms, "cps": cps, "paths": paths, "rings": ring_marks}


def _qtaim_laplacian_map_plot(data, ann, out_base, title="", units="e/A^5", style="color", vlim=5.0,
                              formats=("png", "pdf", "svg"), dpi=300, label_cps=True):
    """Publication-quality lap rho map; returns the written files.

    Contours: +-0.1 ... +-1000 e/A^5, 15 per sign on a logarithmic scale (solid: lap rho < 0,
    charge concentration; dashed: lap rho > 0, depletion; thick: lap rho = 0).  Colour
    (style "color"): diverging red (concentration) - white - blue (depletion), symmetric
    logarithmic scale saturating at +-vlim e/A^5.  Nuclei within the CP tolerance of the
    plane are labelled discs; nuclei up to 1.2 A away are dashed circles (labels of nuclei
    that project onto the same point are joined); CPs of rho in the plane carry their
    lap rho value.  Labels are placed so that they do not overlap.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from matplotlib import patheffects as _pe
    ang = units.lower().startswith("e")
    to_disp = 1.0 if ang else 1.0 / _LAP_AU_TO_E_PER_A5          # e/A^5 -> display units
    L = np.asarray(data["lap"], float) * _LAP_AU_TO_E_PER_A5 * to_disp
    A = CODATA2018_BOHR_IN_ANGSTROM
    x = np.asarray(data["x_bohr"]) * A
    y = np.asarray(data["y_bohr"]) * A
    ext = (x[0], x[-1], y[0], y[-1])
    lv = np.geomspace(0.1, 1000.0, 15) * to_disp
    vl = float(vlim) * to_disp
    lt = 0.1 * to_disp
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                         "xtick.direction": "out", "ytick.direction": "out", "svg.fonttype": "none"})
    asp = (ext[3] - ext[2]) / max(ext[1] - ext[0], 1e-9)
    fig, ax = plt.subplots(figsize=(6.6, 5.6 * asp + 0.9), layout="constrained")
    Xg, Yg = np.meshgrid(x, y)
    im = None
    if style in ("color", "color-white"):
        norm = mcolors.SymLogNorm(linthresh=lt, linscale=0.6, vmin=-vl, vmax=vl, base=10)
        im = ax.imshow(np.clip(L, -vl, vl), extent=ext, origin="lower", cmap=plt.get_cmap("RdBu"), norm=norm,
                       interpolation="bicubic", rasterized=True, zorder=0)
        # color-white: white contour lines on the colour fill (as in J. Phys. Chem. A 2016, 120, 8450, Fig. 3)
        lw, lc = (0.5, "white") if style == "color-white" else (0.42, "#1a1a1a")
    else:
        lw, lc = 0.55, "black"
    ax.contour(Xg, Yg, L, levels=-lv[::-1], colors=lc, linewidths=lw, linestyles="solid", alpha=0.85, zorder=1)
    cpos = ax.contour(Xg, Yg, L, levels=lv, colors=lc, linewidths=lw, linestyles="dashed", alpha=0.85, zorder=1)
    try:
        cpos.set_linestyle((0, (3.0, 2.0)))
    except Exception:
        pass
    ax.contour(Xg, Yg, L, levels=[0.0], colors="black", linewidths=1.05, zorder=2)
    for p in ann["paths"]:
        q = np.asarray(p["xy"]) * A
        if p.get("ring"):                     # a critical ring lying in the plane
            ax.plot(q[:, 0], q[:, 1], color="#2fb344", lw=1.6, zorder=4)
            continue
        ax.plot(q[:, 0], q[:, 1], color="#4a3220", lw=1.0, ls=(0, (4, 3)) if p["dashed"] else "-", zorder=3)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    span = ext[1] - ext[0]
    # nuclei: in-plane discs; out-of-plane projections grouped by position
    obstacles = []                      # display-space boxes already occupied
    groups = []
    for at in ann["atoms"]:
        if at["in_plane"]:
            continue
        for g in groups:
            if np.hypot(g["xy"][0] - at["xy"][0], g["xy"][1] - at["xy"][1]) * A < 0.06:
                g["labels"].append(at["label"]); break
        else:
            groups.append({"xy": at["xy"], "labels": [at["label"]]})
    r_heavy = 0.020 * span
    atom_texts = []
    nna_atoms = []
    for at in ann["atoms"]:
        if not at["in_plane"]:
            continue
        cx, cy = at["xy"][0] * A, at["xy"][1] * A
        if int(at.get("Z", 1)) == 0:        # non-nuclear attractor pseudo-atom: a star, labelled later
            nna_atoms.append(at)
            continue
        atom_texts.append(ax.text(cx, cy, at["label"], ha="center", va="center",
                                  fontsize=6.4 if len(at["label"]) < 4 else 5.6, fontweight="bold", zorder=7,
                                  bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec="black", lw=0.8, alpha=0.95)))
    mk = {"BCP": ("o", "#2fb344", "(3,-1) bond CP"), "RCP": ("^", "#e03131", "(3,+1) ring CP"),
          "CCP": ("s", "#1c7ed6", "(3,+3) cage CP"), "NNA": ("*", "#f2c200", "(3,-3) non-nuclear attractor")}
    seen = set()
    for cp in ann["cps"]:
        m, col, lab = mk.get(cp["type"], ("D", "#888888", cp["type"]))
        ax.plot(cp["xy"][0] * A, cp["xy"][1] * A, m, ms=5.6 if m != "*" else 9, mfc=col, mec="black", mew=0.6,
                zorder=8, label=None if cp["type"] in seen else lab)
        seen.add(cp["type"])
    for at in nna_atoms:
        ax.plot(at["xy"][0] * A, at["xy"][1] * A, "*", ms=10, mfc="#f2c200", mec="black", mew=0.6, zorder=8,
                label=None if "NNA" in seen else "(3,-3) non-nuclear attractor")
        seen.add("NNA")
    rk = {"saddle ring": ("D", "#2fb344", "saddle ring (rank 2, axial symmetry)"),
          "ring of maxima": ("D", "#f2c200", "ring of maxima (rank 2)"),
          "ring of minima": ("D", "#1c7ed6", "ring of minima (rank 2)")}
    for q in ann.get("rings", []):
        m, col, lab = rk.get(q["kind"], ("D", "#888888", q["kind"]))
        ax.plot(q["xy"][0] * A, q["xy"][1] * A, m, ms=5.2, mfc="white", mec=col, mew=1.6, zorder=8,
                label=None if ("ring:" + q["kind"]) in seen else lab)
        seen.add("ring:" + q["kind"])
    for g in groups:
        ax.add_patch(plt.Circle((g["xy"][0] * A, g["xy"][1] * A), 0.6 * r_heavy, facecolor="none",
                                edgecolor="#4d4d4d", lw=0.7, ls=(0, (2, 1.5)), zorder=5))
    ax.set_xlabel("Å"); ax.set_ylabel("Å")
    if seen:
        ax.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.92, borderpad=0.35,
                  handletextpad=0.3, labelspacing=0.3)
    if im is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ticks = [t for t in (-1000, -100, -10, -5, -1, -0.1, 0, 0.1, 1, 5, 10, 100, 1000) if abs(t) <= float(vlim) + 1e-9]
        cb.set_ticks([t * to_disp for t in ticks])
        cb.set_ticklabels([f"{t * to_disp:.3g}" for t in ticks])
        cb.set_label(r"$\nabla^2\rho$ (" + ("e Å$^{-5}$" if ang else "e $a_0^{-5}$") + ")")
        cb.ax.tick_params(labelsize=7.5)
    ax.set_title(title, fontsize=8.8)
    note = ("contours ±0.1 … ±1000 e Å⁻⁵ (logarithmic, 15 per sign); solid: ∇²ρ < 0 (charge concentration),\n"
            "dashed: ∇²ρ > 0 (depletion); thick: ∇²ρ = 0")
    tn = ax.text(0.0, -0.095 if asp >= 0.6 else -0.15, note, transform=ax.transAxes, fontsize=6.0, color="#444444",
                 va="top", ha="left", linespacing=1.3)
    tn.set_in_layout(False)
    fig.canvas.draw()
    fig.set_layout_engine("none")   # freeze the layout: label boxes below are in display space
    rend = fig.canvas.get_renderer()

    import matplotlib.text as _mtext

    def box_of(artist):
        # the text itself (an Annotation's own extent would include its leader line)
        return _mtext.Text.get_window_extent(artist, renderer=rend).expanded(1.10, 1.25)

    def free(bb):
        return all(not bb.overlaps(o) for o in obstacles) and ax.get_window_extent(renderer=rend).contains(bb.x0, bb.y0) \
            and ax.get_window_extent(renderer=rend).contains(bb.x1, bb.y1)

    for child in list(ax.patches):
        obstacles.append(child.get_window_extent(renderer=rend))
    for t in atom_texts:
        bp = t.get_bbox_patch()
        obstacles.append(bp.get_window_extent(renderer=rend) if bp is not None else box_of(t))
    for line in ax.lines:
        if line.get_marker() not in (None, "None", ""):
            obstacles.append(line.get_window_extent(renderer=rend))
    offsets = [(7, 6), (7, -12), (-7, 6), (-7, -12), (10, -3), (-10, -3), (0, 10), (0, -14),
               (16, 14), (-16, 14), (16, -20), (-16, -20), (24, 0), (-24, 0), (0, 22), (0, -26)]
    offsets += [(int(round(r * np.cos(t))), int(round(r * np.sin(t))))
                for r in (32, 44, 58) for t in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)]

    def place(xy, text, **kw):
        best = None
        for dx, dy in offsets:
            t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points",
                            ha="left" if dx > 0 else ("right" if dx < 0 else "center"),
                            va="bottom" if dy > 0 else "top", **kw)
            t.update_positions(rend)          # the offset text is positioned only at draw time
            bb = box_of(t)
            if free(bb):
                if best is not None:
                    best[1].remove()
                obstacles.append(bb); return t
            n_ov = sum(bb.overlaps(o) for o in obstacles)
            if best is None or n_ov < best[0]:
                if best is not None:
                    best[1].remove()
                best = (n_ov, t, bb)
            else:
                t.remove()
        obstacles.append(best[2])
        return best[1]

    if label_cps:
        for cp in sorted(ann["cps"], key=lambda c: {"BCP": 0, "NNA": 1, "RCP": 2, "CCP": 3}.get(c["type"], 4)):
            if not np.isfinite(cp["laplacian"]):
                continue
            val = cp["laplacian"] * _LAP_AU_TO_E_PER_A5 * to_disp
            txt = f"{val:.1f}" if abs(val) >= 10 else f"{val:.2f}"
            place((cp["xy"][0] * A, cp["xy"][1] * A), txt, fontsize=6.8, zorder=9,
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#777777", lw=0.45, alpha=0.93),
                  arrowprops=dict(arrowstyle="-", color="#555555", lw=0.45, shrinkA=0, shrinkB=2.5))
    for at in nna_atoms:
        tg = place((at["xy"][0] * A, at["xy"][1] * A), at["label"], fontsize=6.4, fontweight="bold", zorder=9,
                   arrowprops=dict(arrowstyle="-", color="#555555", lw=0.45, shrinkA=0, shrinkB=4))
        tg.set_path_effects([_pe.withStroke(linewidth=2.4, foreground="white", alpha=0.9)])
    if label_cps:
        _ring_done = set()
        for q in ann.get("rings", []):
            if not np.isfinite(q["laplacian"]) or q["id"] in _ring_done:
                continue                      # one value per ring (all its points are equivalent)
            _ring_done.add(q["id"])
            val = q["laplacian"] * _LAP_AU_TO_E_PER_A5 * to_disp
            txt = f"{val:.1f}" if abs(val) >= 10 else f"{val:.2f}"
            place((q["xy"][0] * A, q["xy"][1] * A), txt, fontsize=6.8, zorder=9,
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#2fb344", lw=0.6, alpha=0.93),
                  arrowprops=dict(arrowstyle="-", color="#555555", lw=0.45, shrinkA=0, shrinkB=2.5))
    for g in groups:                    # nuclei off the plane: lowest priority
        tg = place((g["xy"][0] * A, g["xy"][1] * A), "/".join(g["labels"]), fontsize=6.0, color="#202020", zorder=5,
                   arrowprops=dict(arrowstyle="-", color="#777777", lw=0.4, ls=(0, (2, 1.5)), shrinkA=0, shrinkB=3))
        tg.set_path_effects([_pe.withStroke(linewidth=2.2, foreground="white", alpha=0.85)])
    files = []
    for fmt in formats:
        pth = Path(f"{out_base}.{fmt}")
        fig.savefig(pth, dpi=dpi if fmt == "png" else None, bbox_inches="tight", pad_inches=0.04,
                    bbox_extra_artists=[tn])
        files.append(pth)
    plt.close(fig)
    return files


def _qtaim_laplacian_map_save(data, ann, out_base, meta):
    """Map data for re-plotting (npz) and for the viewer (json, downsampled grid)."""
    np.savez_compressed(f"{out_base}.npz", x_bohr=data["x_bohr"], y_bohr=data["y_bohr"], lap_au=data["lap"],
                        rho_au=data["rho"], origin_bohr=data["origin"], u=data["u"], v=data["v"], normal=data["normal"],
                        annotations=np.array(json.dumps(ann)), meta=np.array(json.dumps(meta)))
    step = max(1, int(np.ceil(max(data["lap"].shape) / 220)))
    sub = np.asarray(data["lap"][::step, ::step] * _LAP_AU_TO_E_PER_A5, np.float32)
    return {"origin_bohr": data["origin"].tolist(), "u": data["u"].tolist(), "v": data["v"].tolist(),
            "normal": data["normal"].tolist(),
            "extent_bohr": [float(data["x_bohr"][0]), float(data["x_bohr"][-1]), float(data["y_bohr"][0]), float(data["y_bohr"][-1])],
            "grid_e_per_A5": {"nx": int(sub.shape[1]), "ny": int(sub.shape[0]),
                              "b64": base64.b64encode(sub.tobytes()).decode("ascii")},
            "definition": data["definition"], "spec": data["spec"],
            "anchors": [[lab, np.asarray(p, float).tolist()] for lab, p in data["anchors"]], **meta}


def _qtaim_laplacian_maps(field, mol, records, bond_paths, state_dir, args, specs=None, title_base="", append=False):
    """All requested Laplacian maps (--laplacian-plane, plus the --qtaim-plane planes).

    A run writes laplacian_maps/laplacian_map_01... afresh (files of an earlier run are
    removed); ``append`` (viewer server) adds maps after the existing ones.
    """
    import importlib.util as _ilu
    if _ilu.find_spec("matplotlib") is None:
        log("Laplacian maps skipped: matplotlib is not installed", "WARN")
        return []
    if specs is None:
        specs = list(getattr(args, "laplacian_plane", None) or [])
        if bool(getattr(args, "laplacian_map_qtaim_planes", True)):
            for t in str(getattr(args, "qtaim_plane", "auto") or "auto").split(";"):
                t = t.strip()
                if t and t.lower() != "none":
                    specs.append(t if t.lower() == "auto" else "atoms:" + t)
    out = Path(state_dir) / "laplacian_maps"; out.mkdir(parents=True, exist_ok=True)
    previous = []
    if append:
        try:
            previous = json.loads((out / "laplacian_maps.json").read_text(encoding="utf-8")).get("maps", [])
        except Exception:
            previous = []
    else:
        for old in out.glob("laplacian_map_*"):
            try:
                old.unlink()
            except OSError:
                pass
    units = str(getattr(args, "laplacian_map_units", "e/A^5"))
    style = str(getattr(args, "laplacian_map_style", "color"))
    fmts = tuple(x.strip() for x in str(getattr(args, "laplacian_map_formats", "png,pdf,svg")).split(",") if x.strip())
    entries = []
    seen = set()
    for k, spec in enumerate(specs, 1):
        try:
            pl = _qtaim_plane_from_spec(spec, mol, records, args)
            key = tuple(np.round(np.r_[pl["origin"], pl["normal"] * np.sign(pl["normal"][np.argmax(np.abs(pl["normal"]))])], 6))
            if key in seen:
                continue
            seen.add(key)
            data = _qtaim_laplacian_map_compute(field, mol, records, pl, args,
                                                extent=getattr(args, "laplacian_map_extent", "auto"))
            ann = _qtaim_laplacian_map_annotations(mol, records, bond_paths, data,
                                                   tol_A=float(getattr(args, "laplacian_map_cp_tolerance", 0.25)),
                                                   rings=getattr(args, "_qtaim_critical_rings", None))
            base = out / f"laplacian_map_{len(previous) + len(entries) + 1:02d}"
            title = f"{title_base}  " + r"$\nabla^2\rho$" + f" — {data['definition']}" if title_base else data["definition"]
            files = _qtaim_laplacian_map_plot(data, ann, base, title=title, units=units, style=style,
                                              vlim=float(getattr(args, "laplacian_map_vlim", 5.0)), formats=fmts)
            meta = {"files": [p.name for p in files], "units_plot": units, "style": style,
                    "points": data["points"], "eval_seconds": data["eval_seconds"], "index": len(previous) + len(entries) + 1}
            entry = _qtaim_laplacian_map_save(data, ann, base, meta)
            entry["annotations"] = ann
            entries.append(entry)
            log(f"QTAIM LAPLACIAN MAP {len(previous) + len(entries)}: {data['definition']} -> {base.name}.{{{','.join(fmts)}}} "
                f"({data['points']} points, {data['eval_seconds']:.1f}s)", "QTAIM")
        except Exception as exc:
            log(f"Laplacian map '{spec}' skipped: {type(exc).__name__}: {exc}", "WARN")
    _atomic_write_json(out / "laplacian_maps.json", {"schema": "qtaim-laplacian-maps-v1", "maps": previous + entries})
    return entries
