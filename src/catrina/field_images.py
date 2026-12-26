"""Images of plane maps and of volumes (PNG), for catrina-field --formats png and the campaigns.

Planes: every property of a plane map drawn as in the analysis window (catrina.plotting: colour map, contour
families of the AIM literature, nuclei in and near the plane), one PNG per property.

Volumes: isosurfaces (scikit-image marching cubes, matplotlib 3D) with the nuclei and the bonds, two views
side by side (perspective and along the first axis), one PNG per property:
    rho       0.05 and 0.002 e/bohr^3 (the second one translucent: the molecular envelope)
    lap       -lap rho = +-0.5 e/bohr^5 (charge concentration solid, depletion translucent)
    elf/lol   0.8 / 0.6
    rdg       0.5, coloured by sign(lambda2) rho when the volume has sl2rho (NCI)
    mo:*      +-0.05 (bohr^-3/2): positive and negative lobes
    others    the 85th percentile of |f|
"""
from __future__ import annotations

import base64

import numpy as np

BOHR_A = 0.529177210903

# plane property name (catrina.wfn_fields) -> plotting.PROPS key
PLANE_KEY = {"rho": "rho", "grad": "grad_norm", "lap": "laplacian", "G": "G", "K": "K", "V": "V", "H": "H",
             "elf": "ELF", "lol": "LOL", "rdg": "RDG", "sl2rho": "sign_lambda2_rho", "iri": "IRI", "esp": "ESP",
             "spin": "spin_density_axis"}
EXTRA_PROPS = {
    "LOL": ("LOL", "", "", 1.0),
    "RDG": ("RDG", "", "", 1.0),
    "IRI": ("IRI", "", "", 1.0),
    "ESP": ("ESP", r"$E_h/e$", r"$E_h/e$", 1.0),
    "sign_lambda2_rho": (r"sign($\lambda_2$)$\rho$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "MO": (r"$\psi$", r"$a_0^{-3/2}$", r"Å$^{-3/2}$", 1.0 / BOHR_A ** 1.5),
}
CPK = {"H": "#FFFFFF", "C": "#909090", "N": "#3050F8", "O": "#FF0D0D", "P": "#FF8000", "S": "#FFFF30",
       "As": "#BD80E3", "Sb": "#9E63B5", "Bi": "#9E4FB5", "V": "#A6A6AB", "Cr": "#8A99C7", "Nb": "#73C2C9",
       "Mo": "#54B5B5", "Tc": "#3B9E9E", "W": "#2194D6", "Re": "#267DAB", "Ce": "#FFFFC7", "Th": "#00BAFF",
       "Pa": "#00A1FF", "U": "#008FFF"}


def _b64(a):
    a = np.ascontiguousarray(np.asarray(a, np.float32))
    return {"b64": base64.b64encode(a.tobytes()).decode(), "shape": list(a.shape)}


def _plane_name(pm):
    n = np.abs(np.asarray(pm.get("normal", [0, 0, 1]), float))
    for ax, lab in ((0, "yz"), (1, "xz"), (2, "xy")):
        if n[ax] > 0.999:
            return f"{lab} plane"
    return f"plane {pm.get('spec', '')}"


def _plane_atoms(pm, atoms):
    o = np.asarray(pm["origin_bohr"], float)
    e1, e2, n = (np.asarray(pm[k], float) for k in ("u", "v", "normal"))
    out = []
    for i, (sym, r) in enumerate(atoms):
        d = np.asarray(r, float) - o
        out.append({"label": f"{sym}{i + 1}", "Z": 1 if sym != "X" else 0, "xy": [float(d @ e1), float(d @ e2)],
                    "in_plane": abs(float(d @ n)) < 0.2})
    return out


def _robust_max(Z, q=99.0):
    """A colour limit that a few values at the nuclei (cusps, the ESP singularity) do not dominate."""
    a = np.abs(np.asarray(Z, float))
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size and np.percentile(a, q) > 0 else (float(a.max()) if a.size else 1.0)


def _mo_norm(Z):
    from matplotlib import colors as mcolors
    v = _robust_max(Z, 99.5) or 1.0
    return mcolors.TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v), "RdBu_r"


def plane_images(stem, pm, atoms, dpi=200):
    """One PNG per property of the plane map pm (wfn_fields.WaveFunctionField.plane layout); returns the paths."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from catrina import plotting as P
    for k, v in EXTRA_PROPS.items():
        P.PROPS.setdefault(k, v)
    ann = {"atoms": _plane_atoms(pm, atoms)}
    files = []
    for name, grid in pm["grids"].items():
        Z = np.asarray(grid, float)
        key = PLANE_KEY.get(name)
        mo = name.startswith("mo")
        if mo:
            key = "MO"
        if key is None:
            key = "MO" if np.nanmin(Z) < 0 < np.nanmax(Z) else "rho"
        data = {"grids": {key: _b64(Z)}, "x_bohr": pm["x_bohr"], "y_bohr": pm["y_bohr"], "annotations": ann,
                "definition": pm.get("spec", "")}
        if key == "ELF" and "rho" in pm["grids"]:
            data["grids"]["rho"] = _b64(pm["grids"]["rho"])
        fig = Figure(figsize=(5.4, 4.6))
        title = (f"orbital {_orb(name)}" if mo else P.PROP_TITLES.get(key, name)) \
            + f" — {_plane_name(pm)}"
        fixed = None
        if key == "MO":
            fixed = _mo_norm(Z * P.PROPS["MO"][3])
        elif key in ("LOL", "RDG", "IRI"):
            from matplotlib import colors as mcolors
            fixed = (mcolors.Normalize(0.0, 1.0 if key == "LOL" else 2.0), "turbo" if key == "LOL" else "viridis")
        elif key in ("ESP", "sign_lambda2_rho"):
            from matplotlib import colors as mcolors
            fac = P.PROPS[key][3]
            Zf = np.where(np.isfinite(Z), Z, 0.0) * fac
            v = (_robust_max(Zf, 97.0) if key == "ESP" else min(_robust_max(Zf, 97.0), 0.5 * fac)) or 1.0
            fixed = (mcolors.SymLogNorm(linthresh=v / 1000, vmin=-v, vmax=v, base=10), "RdBu_r")
            data["grids"][key] = _b64(np.clip(np.where(np.isfinite(Z), Z, 0.0), -v / fac, v / fac))
        try:
            if key == "MO":
                _draw_signed(fig, data, Z * P.PROPS["MO"][3], title, fixed)
            else:
                P.draw_plane_map(fig, data, key, title=title, fixed_norm=fixed)
        except Exception as exc:                                        # pragma: no cover
            fig.clear()
            fig.text(0.5, 0.5, f"{name}: no image ({exc})", ha="center")
        path = f"{stem}_{_safe(name)}.png"
        fig.savefig(path, dpi=dpi)
        files.append(path)
    return files


def _draw_signed(fig, data, Z, title, norm_cmap):
    """An orbital on the plane: colour map, contours +-0.01 ... 0.32 (solid positive, dashed negative), nuclei."""
    from catrina import plotting as P
    fig.clear()
    x = np.asarray(data["x_bohr"]) * BOHR_A
    y = np.asarray(data["y_bohr"]) * BOHR_A
    ax = fig.add_subplot(111)
    norm, cmap = norm_cmap
    im = ax.imshow(Z, extent=(x[0], x[-1], y[0], y[-1]), origin="lower", cmap=cmap, norm=norm,
                   interpolation="bicubic", rasterized=True)
    X, Y = np.meshgrid(x, y)
    lv = np.array([0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]) / BOHR_A ** 1.5
    lv = lv[lv < np.nanmax(np.abs(Z))]
    if len(lv):
        ax.contour(X, Y, Z, levels=lv, colors="#1a1a1a", linewidths=0.5)
        ax.contour(X, Y, Z, levels=-lv[::-1], colors="#1a1a1a", linewidths=0.5, linestyles="dashed")
    if np.nanmin(Z) < 0 < np.nanmax(Z):
        ax.contour(X, Y, Z, levels=[0.0], colors="black", linewidths=1.0)
    P.draw_overlays(ax, data["annotations"], BOHR_A, x[-1] - x[0], show_cps=False, show_paths=False)
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(y[0], y[-1]); ax.set_aspect("equal")
    ax.set_xlabel("Å"); ax.set_ylabel("Å")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(r"$\psi$ (Å$^{-3/2}$)")
    ax.set_title(title, fontsize=9)
    fig.text(0.01, 0.005, "contours ±0.01, 0.02, 0.04 … a₀^-3/2; solid positive, dashed negative, thick: node",
             fontsize=6.2, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))


def _orb(name):
    """'mo:homo-1' or 'mo_homo-1' -> 'HOMO-1'."""
    return str(name)[3:].upper()


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_+" else "_" for ch in str(name))


# ------------------------------------------------------------------------------------------------- volumes
def _iso_levels(name, V, fields):
    """[(isovalue, colour, alpha, label)] of a volume property."""
    a = float(np.nanmax(np.abs(V))) or 1.0
    if name == "rho":
        return [(0.05, "#3b6fb6", 0.85, "ρ = 0.05"), (0.002, "#9ec3e6", 0.18, "ρ = 0.002")]
    if name == "lap":
        return [(-0.5, "#1f7a3a", 0.85, "∇²ρ = −0.5 (concentration)"), (0.5, "#c0504d", 0.25, "∇²ρ = +0.5")]
    if name == "elf":
        return [(0.8, "#7b3fa0", 0.8, "ELF = 0.8")]
    if name == "lol":
        return [(0.6, "#7b3fa0", 0.8, "LOL = 0.6")]
    if name == "rdg":
        return [(0.5, "#2a9d8f", 0.8, "RDG = 0.5")]
    if name.startswith("mo"):
        v = 0.05 if a > 0.06 else 0.5 * a
        return [(v, "#d1495b", 0.85, f"+{v:g}"), (-v, "#2e86ab", 0.85, f"−{v:g}")]
    q = float(np.nanpercentile(np.abs(V), 99.5)) * 0.3 or 0.5 * a
    if np.nanmin(V) < 0 < np.nanmax(V):
        return [(q, "#d1495b", 0.8, f"+{q:.3g}"), (-q, "#2e86ab", 0.8, f"−{q:.3g}")]
    return [(q, "#3b6fb6", 0.8, f"{q:.3g}")]


SURFACE_STATUS = {}        # per field of the last volume_images call: drawn / no_crossing for every surface


def volume_images(stem, origin, axes, fields, atoms, dpi=170, max_points=90):
    """One PNG per volume property: isosurfaces, nuclei and bonds in two views. Returns the paths."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage import measure
    origin = np.asarray(origin, float)
    axes = np.asarray(axes, float)                 # rows: the grid steps (bohr); r = origin + idx @ axes, any grid
    R = np.array([r for _, r in atoms], float) * BOHR_A
    syms = [s for s, _ in atoms]
    files = []
    for name, V in fields.items():
        V = np.asarray(V, float)
        stride = max(1, int(np.ceil(max(V.shape) / max_points)))
        Vs = V[::stride, ::stride, ::stride]
        ax_s = axes * stride * BOHR_A               # steps of the strided grid (A), full affine (rotated/skewed ok)
        org = origin * BOHR_A

        def to_xyz(iv):
            return org + np.asarray(iv, float) @ ax_s
        surfs = []
        status = []
        nci = name == "sl2rho" and "rdg" in fields
        if nci:
            # NCI: the RDG = 0.5 surface where the density is small (|sign(l2) rho| < 0.05), coloured by
            # sign(lambda2) rho (blue attractive, green van der Waals, red repulsive)
            R_ = np.asarray(fields["rdg"], float)[::stride, ::stride, ::stride]
            Rm = np.where(np.abs(Vs) < 0.05, R_, 2.0)
            if np.nanmin(Rm) < 0.5 < np.nanmax(Rm):
                verts, faces, _n, _v = measure.marching_cubes(Rm, level=0.5)
                idx = np.clip(np.rint(verts).astype(int), 0, np.array(Vs.shape) - 1)
                val = Vs[idx[:, 0], idx[:, 1], idx[:, 2]][faces].mean(1)
                from matplotlib import colors as mcolors
                cols = matplotlib.colormaps["jet"](mcolors.Normalize(-0.05, 0.05)(val))
                surfs.append((to_xyz(verts), faces, cols, 0.9, "NCI: RDG = 0.5, colour sign(λ2)ρ ∈ [−0.05, 0.05]"))
                status.append({"surface": "nci", "status": "drawn", "triangles": int(len(faces))})
            else:
                status.append({"surface": "nci", "status": "no_crossing"})   # no low-density, low-gradient region
        for iso, col, al, lab in ([] if nci else _iso_levels(name, Vs, fields)):
            if not (np.nanmin(Vs) < iso < np.nanmax(Vs)):
                status.append({"surface": lab, "status": "no_crossing"})
                continue
            # the level is inside the field range: a failure of marching cubes here is real and is raised
            verts, faces, _n, _v = measure.marching_cubes(Vs, level=iso)
            surfs.append((to_xyz(verts), faces, col, al, lab))
            status.append({"surface": lab, "status": "drawn", "triangles": int(len(faces))})
        fig = Figure(figsize=(9.6, 4.6))
        n1 = np.array(Vs.shape) - 1
        corners = to_xyz(np.array([[i, j, k] for i in (0, n1[0]) for j in (0, n1[1]) for k in (0, n1[2])]))
        lo, hi = corners.min(0), corners.max(0)
        for k, (elev, azim, ttl) in enumerate(((22, -58, "perspective"), (0, 0, "along x"))):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            for verts, faces, col, al, lab in surfs:
                pc = Poly3DCollection(verts[faces], facecolors=col, edgecolor="none", alpha=al)
                ax.add_collection3d(pc)
            for i, (s, r) in enumerate(zip(syms, R)):
                ax.scatter(*r, s=90 if s != "H" else 40, c=CPK.get(s, "#d0d0d0"), edgecolors="black",
                           linewidths=0.6, depthshade=False, zorder=10)
                ax.text(r[0], r[1], r[2], f" {s}{i + 1}", fontsize=7)
            for i in range(len(R)):
                for j in range(i + 1, len(R)):
                    d = np.linalg.norm(R[i] - R[j])
                    if d < 1.25 * (_radius(syms[i]) + _radius(syms[j])):
                        ax.plot(*zip(R[i], R[j]), color="#444444", lw=1.6)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
            try:
                ax.set_box_aspect(tuple(hi - lo))
            except Exception:
                pass
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel("x (Å)", fontsize=7); ax.set_ylabel("y (Å)", fontsize=7); ax.set_zlabel("z (Å)", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.set_title(ttl, fontsize=8)
        rng_txt = f"field range {np.nanmin(Vs):.3g} .. {np.nanmax(Vs):.3g}"
        labels = ", ".join(s[4] for s in surfs) or ("no noncovalent-interaction region (RDG = 0.5 with "
                                                     "|sign(λ2)ρ| < 0.05)" if nci else "no isosurface in the box")
        labels += f"  [{rng_txt}]"
        SURFACE_STATUS[name] = status
        ttl = f"orbital {_orb(name)}" if name.startswith("mo") else name
        fig.suptitle(f"{ttl}: {labels}", fontsize=9)
        path = f"{stem}_{_safe(name)}_3d.png"
        fig.savefig(path, dpi=dpi)
        files.append(path)
    return files


def _radius(s):
    return {"H": 0.32, "C": 0.75, "N": 0.71, "O": 0.66, "P": 1.07, "As": 1.19, "Sb": 1.39, "Bi": 1.48}.get(s, 1.4)
