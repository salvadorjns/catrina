"""Publication-quality maps of a property on a plane (matplotlib).

The grids come from the analysis server in atomic units; this module chooses units,
contour levels, colour scales and overlays (nuclei, critical points, bond paths, critical
rings) and draws them on a matplotlib Figure.
"""
from __future__ import annotations

import base64

import numpy as np
from matplotlib import colors as mcolors
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

BOHR_A = 0.529177210903
# property -> (label, au unit, angstrom-based unit, factor au->angstrom-based)
PROPS = {
    "rho": (r"$\rho$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "laplacian": (r"$\nabla^2\rho$", r"e $a_0^{-5}$", r"e Å$^{-5}$", 1.0 / BOHR_A ** 5),
    "neg_laplacian": (r"$L=-\nabla^2\rho$", r"e $a_0^{-5}$", r"e Å$^{-5}$", 1.0 / BOHR_A ** 5),
    "grad_norm": (r"$|\nabla\rho|$", r"e $a_0^{-4}$", r"e Å$^{-4}$", 1.0 / BOHR_A ** 4),
    "G": (r"$G$", r"$E_h\,a_0^{-3}$", r"$E_h$ Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "K": (r"$K$", r"$E_h\,a_0^{-3}$", r"$E_h$ Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "V": (r"$V$", r"$E_h\,a_0^{-3}$", r"$E_h$ Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "H": (r"$H$", r"$E_h\,a_0^{-3}$", r"$E_h$ Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "ELF": ("ELF", "", "", 1.0),
    "spin_density_axis": (r"$\mathbf{m}\cdot\hat{M}$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "spin_density": (r"$|\mathbf{m}|$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "m_x": (r"$m_x$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "m_y": (r"$m_y$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
    "m_z": (r"$m_z$", r"e $a_0^{-3}$", r"e Å$^{-3}$", 1.0 / BOHR_A ** 3),
}
SPIN_SIGNED = {"spin_density_axis", "m_x", "m_y", "m_z"}
PROP_TITLES = {"rho": "Electron density", "laplacian": "Laplacian of the electron density",
               "neg_laplacian": "L = -Laplacian of the electron density", "grad_norm": "Gradient norm of the density",
               "G": "Lagrangian kinetic energy density G", "K": "Hamiltonian kinetic energy density K",
               "V": "Potential energy density V (local virial)", "H": "Total energy density H",
               "ELF": "Electron localization function", "spin_density_axis": "Spin density along the magnetization",
               "spin_density": "Spin magnetization density |m|", "m_x": "Spin magnetization m_x",
               "m_y": "Spin magnetization m_y", "m_z": "Spin magnetization m_z",
               "LOL": "Localized-orbital locator", "RDG": "Reduced density gradient (NCI)",
               "sign_lambda2_rho": "sign(lambda2) rho (NCI)", "IRI": "Interaction region indicator",
               "IGMH": "IGMH delta g", "ESP": "Molecular electrostatic potential"}
CP_STYLE = {"BCP": ("o", "#2FB344", "(3,-1) bond CP"), "RCP": ("^", "#E5484D", "(3,+1) ring CP"),
            "CCP": ("s", "#3B82F6", "(3,+3) cage CP"), "NNA": ("*", "#F2C200", "(3,-3) non-nuclear attractor")}
STYLES = {"color": "Colour and dark contours", "color-white": "Colour and white contours",
          "lines": "Contour lines only", "color-only": "Colour only"}


def decode_grid(g: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(g["b64"]), np.float32).reshape(g["shape"]).astype(float)


def _series(lo_exp, hi_exp, mult=(1, 2, 4, 8)):
    return np.array([m * 10.0 ** e for e in range(lo_exp, hi_exp + 1) for m in mult])


def levels_for(prop: str, angstrom: bool, data: np.ndarray):
    """(levels, signed) of the contour lines: logarithmic families, as in the AIM literature."""
    vmax = float(np.nanmax(np.abs(data))) if data.size else 1.0
    if prop in ("ELF", "LOL"):
        return np.round(np.arange(0.05, 1.0, 0.05), 2), False
    if prop in ("RDG", "IRI"):
        return np.round(np.arange(0.1, 2.01, 0.1), 2), False
    if prop in ("ESP", "sign_lambda2_rho"):
        lv = _series(-4, 2, (1, 2, 4, 8))
        return lv[lv <= vmax * 1.0001], True
    if prop in ("laplacian", "neg_laplacian"):
        if angstrom:
            lv = np.geomspace(0.1, 1000.0, 15)            # ±0.1 ... ±1000 e/A^5, 15 per sign
        else:
            lv = _series(-3, 2, (2, 4, 8))                 # ±0.002 ... ±800 au (Bader)
        return lv[lv <= vmax * 1.0001], True
    if prop in ("K", "V", "H"):
        lv = _series(-3, 3, (1, 2, 4, 8))
        return lv[lv <= vmax * 1.0001], True
    if prop in SPIN_SIGNED:
        lv = _series(-4, 1, (1, 2, 4, 8))
        return lv[lv <= vmax * 1.0001], True
    lv = _series(-3, 3, (1, 2, 4, 8))                     # rho, |grad rho|, G
    lv = lv[(lv <= vmax * 1.0001)]
    return lv, False


def norm_for(prop: str, angstrom: bool, data: np.ndarray, vlim: float | None):
    vmax = float(np.nanmax(np.abs(data))) if data.size else 1.0
    if prop == "ELF":
        return mcolors.Normalize(0.0, 1.0), "turbo"
    if prop in ("laplacian", "neg_laplacian"):
        lin = 0.1 if angstrom else 0.004
        v = float(vlim) if vlim else (5.0 if angstrom else 0.2)
        cmap = "RdBu" if prop == "laplacian" else "RdBu_r"
        return mcolors.SymLogNorm(linthresh=lin, linscale=0.6, vmin=-v, vmax=v, base=10), cmap
    if prop in ("K", "V", "H"):
        v = float(vlim) if vlim else min(vmax, 2.0 if not angstrom else 15.0)
        return mcolors.SymLogNorm(linthresh=v / 1000.0, linscale=0.6, vmin=-v, vmax=v, base=10), "PuOr_r"
    if prop in SPIN_SIGNED:
        v = float(vlim) if vlim else max(vmax, 1e-8)
        return mcolors.SymLogNorm(linthresh=v / 1000.0, linscale=0.6, vmin=-v, vmax=v, base=10), "RdBu_r"
    lo = 1e-3 if not angstrom else 1e-3 / BOHR_A ** 3
    hi = float(vlim) if vlim else max(vmax, lo * 10)
    cmap = {"rho": "inferno", "grad_norm": "viridis", "G": "plasma"}.get(prop, "inferno")
    return mcolors.LogNorm(vmin=lo, vmax=hi), cmap


def draw_plane_map(fig, data: dict, prop: str, *, style: str = "color", angstrom: bool = True,
                   vlim: float | None = None, show_atoms=True, label_atoms=True, show_cps=True,
                   label_cps=False, show_paths=True, title: str | None = None, footnote=True,
                   axis_unit: str = "angstrom", lcps: list | None = None, fixed_norm=None):
    """Draw ``prop`` of a plane-grid response on ``fig`` (cleared).  Returns the axes.

    ``fixed_norm``: (norm, cmap) to reuse, so that a zoomed and re-evaluated map keeps the colour
    scale of the whole map; the norm used is stored in ``fig.catrina_norm``.

    ``lcps``: atomic Laplacian CPs on the plane (``project_lcps``), drawn as small markers."""
    fig.clear()
    L = PROPS[prop]
    fac = L[3] if angstrom else 1.0
    Z = decode_grid(data["grids"][prop]) * fac
    if prop == "ELF" and "rho" in data.get("grids", {}):
        # ELF tends to 1 in the far tails, where one orbital dominates; it is not drawn where
        # rho < 1e-4 au, so the map shows the molecule and not its asymptotic region
        Z = np.where(decode_grid(data["grids"]["rho"]) < 1e-4, 0.0, Z)
    s = BOHR_A if axis_unit == "angstrom" else 1.0
    x = np.asarray(data["x_bohr"]) * s
    y = np.asarray(data["y_bohr"]) * s
    ext = (x[0], x[-1], y[0], y[-1])
    ax = fig.add_subplot(111)
    norm, cmap = fixed_norm if fixed_norm is not None else norm_for(prop, angstrom, Z, vlim)
    fig.catrina_norm = (norm, cmap)
    im = None
    if style in ("color", "color-white", "color-only"):
        Zc = Z
        if isinstance(norm, mcolors.LogNorm):
            Zc = np.clip(Z, norm.vmin, None)
        elif isinstance(norm, mcolors.SymLogNorm):
            Zc = np.clip(Z, norm.vmin, norm.vmax)
        im = ax.imshow(Zc, extent=ext, origin="lower", cmap=cmap, norm=norm, interpolation="bicubic",
                       rasterized=True, zorder=0)
    lv, signed = levels_for(prop, angstrom, Z)
    if style != "color-only" and len(lv):
        lc = "white" if style == "color-white" else ("#1a1a1a" if style == "color" else "black")
        lw = 0.5 if style == "color-white" else (0.45 if style == "color" else 0.6)
        Xg, Yg = np.meshgrid(x, y)
        if signed:
            neg = [v for v in (-lv[::-1]) if v >= Z.min()]
            pos = [v for v in lv if v <= Z.max()]
            if neg:
                ax.contour(Xg, Yg, Z, levels=neg, colors=lc, linewidths=lw, linestyles="solid", alpha=0.9, zorder=1)
            if pos:
                cs = ax.contour(Xg, Yg, Z, levels=pos, colors=lc, linewidths=lw, linestyles="dashed", alpha=0.9, zorder=1)
                try:
                    cs.set_linestyle((0, (3.0, 2.0)))
                except Exception:
                    pass
            if Z.min() < 0 < Z.max():
                ax.contour(Xg, Yg, Z, levels=[0.0], colors="black" if style != "color-white" else "#202020",
                           linewidths=1.1, zorder=2)
        else:
            ax.contour(Xg, Yg, Z, levels=lv, colors=lc, linewidths=lw, alpha=0.9, zorder=1)
    span = ext[1] - ext[0]
    legend = draw_overlays(ax, data.get("annotations", {}) or {}, s, span, show_atoms=show_atoms,
                           label_atoms=label_atoms, show_cps=show_cps, label_cps=label_cps, show_paths=show_paths,
                           angstrom=angstrom)
    legend += draw_lcps(ax, lcps, s)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    unit = "Å" if axis_unit == "angstrom" else r"$a_0$"
    ax.set_xlabel(unit); ax.set_ylabel(unit)
    ax.tick_params(direction="out", labelsize=8)
    if legend:
        ax.legend(handles=legend, loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92, borderpad=0.35,
                  handletextpad=0.3, labelspacing=0.3)
    if im is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        u = L[2] if angstrom else L[1]
        cb.set_label(f"{L[0]}" + (f" ({u})" if u else ""))
        cb.ax.tick_params(labelsize=7.5)
        if isinstance(norm, mcolors.SymLogNorm):
            v = norm.vmax
            ticks = [t for t in (-1000, -100, -10, -5, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 5, 10, 100, 1000)
                     if abs(t) <= v * 1.0001 and (abs(t) >= norm.linthresh or t == 0)]
            if len(ticks) >= 3:
                cb.set_ticks(ticks)
                cb.set_ticklabels([f"{t:g}" for t in ticks])
    if title is None:
        title = f"{PROP_TITLES.get(prop, prop)} — {data.get('definition', '')}"
    if title:
        ax.set_title(title, fontsize=9)
    if footnote and style != "color-only" and len(lv):
        if prop in ("laplacian", "neg_laplacian"):
            rng = "±0.1 … ±1000 e Å⁻⁵ (logarithmic, 15 per sign)" if angstrom else "±0.002, 0.004, 0.008 × 10ⁿ au"
            sgn = "solid: ∇²ρ < 0 (charge concentration), dashed: ∇²ρ > 0 (depletion)" if prop == "laplacian" \
                else "solid: L < 0 (depletion), dashed: L > 0 (concentration)"
            note = f"contours {rng}; {sgn}; thick: zero"
        elif prop == "ELF":
            note = "contours every 0.05"
        else:
            note = "contours 1, 2, 4, 8 × 10ⁿ" + (" (signed; dashed: positive)" if signed else "")
        fig.text(0.01, 0.005, note, fontsize=6.2, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return ax


LCP_STYLE = {"CC": ("o", "#E4007C", "L: concentration (3,−3)"), "saddle(3,+1)": ("o", "#00B3C7", "L: hole (3,+1)"),
             "saddle(3,-1)": ("d", "#FF8A1F", "L: saddle (3,−1)"), "CD": ("d", "#4C6EF5", "L: minimum (3,+3)")}


def project_lcps(atoms: dict, data: dict, tol_bohr: float = 0.2):
    """Atomic Laplacian CPs (records of laplacian_cps.json) that lie on the map plane, in plane
    coordinates (bohr).  A degenerate ring is marked where it crosses the plane."""
    o = np.asarray(data["origin_bohr"], float)
    u, v, w = (np.asarray(data[k], float) for k in ("u", "v", "normal"))
    out = []
    for lab, rec in (atoms or {}).items():
        for c in rec.get("cps", []):
            base = str(c.get("type", "")).replace(" ring", "")
            base = {"saddle": "saddle(3,-1)"}.get(base, base)
            if c.get("degenerate") and c.get("ring_center_bohr") is not None:
                C = np.asarray(c["ring_center_bohr"], float)
                nrm = np.asarray(c["ring_normal"], float)
                nrm = nrm / max(np.linalg.norm(nrm), 1e-12)
                R = float(c.get("ring_radius_bohr", 0.0))
                a1 = np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0])
                a1 /= np.linalg.norm(a1)
                a2 = np.cross(nrm, a1)
                a0, b, cc = float((C - o) @ w), R * float(a1 @ w), R * float(a2 @ w)
                h = float(np.hypot(b, cc))
                if h < 1e-12 or abs(a0) > h:
                    continue
                ph0, dph = float(np.arctan2(cc, b)), float(np.arccos(np.clip(-a0 / h, -1.0, 1.0)))
                for ph in {round(ph0 + dph, 10), round(ph0 - dph, 10)}:
                    P = C + R * (np.cos(ph) * a1 + np.sin(ph) * a2)
                    out.append({"type": base, "ring": True, "atom": lab, "xy": [float((P - o) @ u), float((P - o) @ v)]})
                continue
            P = np.asarray(c["position_bohr"], float)
            if abs(float((P - o) @ w)) < tol_bohr:
                out.append({"type": base, "ring": False, "atom": lab, "xy": [float((P - o) @ u), float((P - o) @ v)]})
    return out


def draw_lcps(ax, lcps: list, s: float):
    """Markers of the atomic Laplacian CPs on a map; returns legend handles."""
    legend, seen = [], set()
    for q in lcps or []:
        m, col, lab = LCP_STYLE.get(q["type"], ("d", "#888888", q["type"]))
        big = q["type"] in ("CC", "saddle(3,+1)")
        ax.plot(q["xy"][0] * s, q["xy"][1] * s, m, ms=5.0 if big else 4.2, mfc="white" if q.get("ring") else col,
                mec=col if q.get("ring") else "white", mew=1.4 if q.get("ring") else 0.7, zorder=9)
        if q["type"] not in seen:
            legend.append(Line2D([], [], marker=m, ls="", mfc=col, mec="white", mew=0.7, ms=5.5, label=lab))
            seen.add(q["type"])
    return legend


def draw_overlays(ax, ann: dict, s: float, span: float, *, show_atoms=True, label_atoms=True, show_cps=True,
                  label_cps=False, show_paths=True, angstrom=True, path_color="#5a3d26", path_width=1.1):
    """Nuclei, critical points, bond paths and critical rings on a map; returns legend handles.

    ``s`` converts bohr to the axis unit, ``span`` is the window width in that unit."""
    if show_paths:
        for p in ann.get("paths", []):
            q = np.asarray(p["xy"]) * s
            if p.get("ring"):
                ax.plot(q[:, 0], q[:, 1], color="#2FB344", lw=1.6, zorder=4)
            else:
                ax.plot(q[:, 0], q[:, 1], color=path_color, lw=path_width, ls=(0, (4, 3)) if p.get("dashed") else "-",
                        zorder=3, solid_capstyle="round")
    legend = []
    if show_atoms:
        for at in ann.get("atoms", []):
            cx, cy = at["xy"][0] * s, at["xy"][1] * s
            if int(at.get("Z", 1)) == 0:
                ax.plot(cx, cy, "*", ms=11, mfc="#F2C200", mec="black", mew=0.6, zorder=8)
                continue
            if at.get("in_plane"):
                r = (0.022 if at.get("Z", 1) > 2 else 0.017) * span
                circ = Circle((cx, cy), r, facecolor="white", edgecolor="black", lw=0.8, zorder=6, alpha=0.96)
                ax.add_patch(circ)
                if label_atoms:
                    ax.text(cx, cy, at["label"], ha="center", va="center", zorder=7, fontweight="bold",
                            fontsize=6.6 if len(at["label"]) < 4 else 5.6, clip_on=True)
            else:
                circ = Circle((cx, cy), 0.013 * span, facecolor="none", edgecolor="#555555", lw=0.7,
                              ls=(0, (2, 1.5)), zorder=5)
                ax.add_patch(circ)
                if label_atoms:
                    t = ax.text(cx + 0.018 * span, cy + 0.012 * span, at["label"], fontsize=6.0, color="#303030",
                                zorder=6, clip_on=True)
                    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white", alpha=0.85)])
    if show_cps:
        seen = set()
        for cp in ann.get("cps", []):
            m, col, lab = CP_STYLE.get(cp["type"], ("D", "#888888", cp["type"]))
            ax.plot(cp["xy"][0] * s, cp["xy"][1] * s, m, ms=5.5 if m != "*" else 9, mfc=col, mec="black", mew=0.6,
                    zorder=8)
            if cp["type"] not in seen:
                legend.append(Line2D([], [], marker=m, ls="", mfc=col, mec="black", mew=0.6, ms=6, label=lab))
                seen.add(cp["type"])
            if label_cps and np.isfinite(cp.get("laplacian", np.nan)):
                val = cp["laplacian"] * (PROPS["laplacian"][3] if angstrom else 1.0)
                txt = f"{val:.1f}" if abs(val) >= 10 else f"{val:.2f}"
                ax.annotate(txt, (cp["xy"][0] * s, cp["xy"][1] * s), xytext=(6, 6), textcoords="offset points", annotation_clip=True,
                            fontsize=6.6, zorder=9,
                            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#777777", lw=0.45, alpha=0.93))
        rseen = set()
        for q in ann.get("rings", []):
            ax.plot(q["xy"][0] * s, q["xy"][1] * s, "D", ms=5.2, mfc="white", mec="#2FB344", mew=1.6, zorder=8)
            if q["kind"] not in rseen:
                legend.append(Line2D([], [], marker="D", ls="", mfc="white", mec="#2FB344", mew=1.6, ms=6,
                                     label=f"{q['kind']} (rank 2)"))
                rseen.add(q["kind"])
    return legend


# ----------------------------------------------------------------------------------------------
# Vector maps: gradient paths (trajectories of the gradient field) and direction arrows
VECTOR_FIELDS = {"rho": "Gradient of the electron density, ∇ρ", "L": "Gradient of L = −∇²ρ"}
VECTOR_MODES = {"paths": "Gradient paths (trajectories)", "arrows": "Arrows (direction field)"}
PATH_PALETTE = ["#2b4c7e", "#b03a5b", "#2f7d5d", "#6a4c93", "#1f8a9e", "#8c6d1f", "#4a4a4a", "#7d3c2c"]
IAS_COLOR = "#E07B00"


def vector_components(data: dict, field: str):
    """In-plane components (U, V) of the gradient of ``field`` on the map grid (atomic units).

    For rho they are the analytic gradient projected on the plane axes.  For L they are central
    finite differences of the analytic L on the map grid (the in-plane gradient of L)."""
    grids = data.get("grids", {})
    if field == "rho":
        return decode_grid(grids["grad_u"]), decode_grid(grids["grad_v"])
    L = decode_grid(grids["neg_laplacian"])
    gy, gx = np.gradient(L, np.asarray(data["y_bohr"], float), np.asarray(data["x_bohr"], float))
    return gx, gy


def _interp2(x, y, Z, px, py):
    """Bilinear interpolation of Z (rows y, columns x) at (px, py)."""
    i = np.clip(np.searchsorted(x, px) - 1, 0, len(x) - 2)
    j = np.clip(np.searchsorted(y, py) - 1, 0, len(y) - 2)
    tx = (px - x[i]) / (x[i + 1] - x[i])
    ty = (py - y[j]) / (y[j + 1] - y[j])
    return ((1 - tx) * (1 - ty) * Z[j, i] + tx * (1 - ty) * Z[j, i + 1] + (1 - tx) * ty * Z[j + 1, i]
            + tx * ty * Z[j + 1, i + 1])


def _ias_directions(x, y, U, V, px, py, h):
    """In-plane directions of the interatomic-surface trace at a BCP: the eigenvector of the
    in-plane Hessian with the negative eigenvalue (rho is a maximum across the bond).  Returns
    None unless the in-plane Hessian has one negative and one positive eigenvalue."""
    Ux = (_interp2(x, y, U, px + h, py) - _interp2(x, y, U, px - h, py)) / (2 * h)
    Uy = (_interp2(x, y, U, px, py + h) - _interp2(x, y, U, px, py - h)) / (2 * h)
    Vx = (_interp2(x, y, V, px + h, py) - _interp2(x, y, V, px - h, py)) / (2 * h)
    Vy = (_interp2(x, y, V, px, py + h) - _interp2(x, y, V, px, py - h)) / (2 * h)
    J = np.array([[Ux, 0.5 * (Uy + Vx)], [0.5 * (Uy + Vx), Vy]], float)
    w, vec = np.linalg.eigh(J)
    if not (w[0] < 0 < w[1]):
        return None
    return vec[:, 0]


def draw_vector_map(fig, data: dict, field: str = "rho", mode: str = "paths", *, seeds: int = 48,
                    ias: bool = True, background: str = "rho", color_by_atom: bool = True, show_atoms=True,
                    label_atoms=True, show_cps=True, show_paths=True, title: str | None = None, footnote=True,
                    axis_unit: str = "angstrom", lcps: list | None = None):
    """Draw a vector map of the gradient of rho or of L on ``fig`` (cleared).  Returns the axes.

    paths: gradient paths of rho leave each nucleus in the plane on a circle of ``seeds`` start
    points and follow -grad rho; with ``ias`` the traces of the interatomic surfaces are drawn
    from the BCPs in the plane.  For L the field lines are seeded evenly over the window.
    arrows: unit arrows of the gradient direction coloured by log10 of its norm."""
    fig.clear()
    s = BOHR_A if axis_unit == "angstrom" else 1.0
    xb = np.asarray(data["x_bohr"], float)
    yb = np.asarray(data["y_bohr"], float)
    x, y = xb * s, yb * s
    ext = (x[0], x[-1], y[0], y[-1])
    span = ext[1] - ext[0]
    dx = x[1] - x[0]
    ax = fig.add_subplot(111)
    U, V = vector_components(data, field)
    grids = data.get("grids", {})
    rho = decode_grid(grids["rho"]) if "rho" in grids else None
    ann = data.get("annotations", {}) or {}
    Xg, Yg = np.meshgrid(x, y)
    # faint contours of rho or L behind the vectors
    if background == "rho" and rho is not None:
        lv = _series(-3, 3, (1, 2, 4, 8))
        lv = lv[lv <= float(rho.max())]
        if len(lv):
            ax.contour(Xg, Yg, rho, levels=lv, colors="#a7aec0", linewidths=0.35, alpha=0.85, zorder=0)
    elif background == "L" and "neg_laplacian" in grids:
        Lg = decode_grid(grids["neg_laplacian"])
        lv, _ = levels_for("neg_laplacian", False, Lg)
        pos = [v for v in lv if v <= Lg.max()]
        neg = [v for v in -lv[::-1] if v >= Lg.min()]
        if pos:
            ax.contour(Xg, Yg, Lg, levels=pos, colors="#c9a0b4", linewidths=0.4, zorder=0)
        if neg:
            ax.contour(Xg, Yg, Lg, levels=neg, colors="#8fbcc6", linewidths=0.4, linestyles="dashed", zorder=0)
    legend = []
    mag = np.hypot(U, V)
    note = ""
    if mode == "arrows":
        step = max(1, len(x) // 34)
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))
        Us, Vs, Ms = U[sl], V[sl], mag[sl]
        keep = Ms > 0
        if field == "rho" and rho is not None:
            keep &= rho[sl] > 1e-5
        with np.errstate(divide="ignore", invalid="ignore"):
            C = np.log10(np.where(keep, Ms, np.nan))
            Ud = np.where(keep, Us / Ms, np.nan)
            Vd = np.where(keep, Vs / Ms, np.nan)
        q = ax.quiver(Xg[sl], Yg[sl], Ud, Vd, C, cmap="viridis", pivot="mid", angles="xy", scale_units="xy",
                      scale=1.0 / (0.78 * step * dx), width=0.0026, headwidth=3.8, headlength=4.4,
                      headaxislength=3.9, zorder=2)
        cb = fig.colorbar(q, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(r"$\log_{10}|\nabla\rho|$ (au)" if field == "rho" else r"$\log_{10}|\nabla L|$ (au)")
        cb.ax.tick_params(labelsize=7.5)
        note = "unit arrows along the in-plane gradient; colour: log10 of its norm"
    elif field == "rho":
        r0 = max(3.0 * dx, 0.05 if axis_unit == "angstrom" else 0.1)
        k = 0
        lw = 0.55 if seeds <= 64 else 0.42
        for at in ann.get("atoms", []):
            if not (at.get("in_plane") or int(at.get("Z", 1)) == 0):
                continue
            cx, cy = at["xy"][0] * s, at["xy"][1] * s
            if not (ext[0] < cx < ext[1] and ext[2] < cy < ext[3]):
                continue
            t = np.linspace(0.0, 2.0 * np.pi, int(seeds), endpoint=False) + np.pi / max(int(seeds), 1)
            pts = np.column_stack((cx + r0 * np.cos(t), cy + r0 * np.sin(t)))
            ok = (pts[:, 0] > ext[0]) & (pts[:, 0] < ext[1]) & (pts[:, 1] > ext[2]) & (pts[:, 1] < ext[3])
            col = PATH_PALETTE[k % len(PATH_PALETTE)] if color_by_atom else "#2e3440"
            k += 1
            if ok.any():
                ax.streamplot(x, y, U, V, start_points=pts[ok], integration_direction="backward",
                              broken_streamlines=False, color=col, linewidth=lw, arrowstyle="-", maxlength=8.0,
                              zorder=2)
        legend.append(Line2D([], [], color="#2e3440", lw=0.8, label="gradient paths of ρ"))
        if ias:
            n_ias = 0
            for cp in ann.get("cps", []):
                if cp.get("type") != "BCP" or abs(float(cp.get("dist", 1.0))) > 0.05:
                    continue
                px, py = cp["xy"][0] * s, cp["xy"][1] * s
                if not (ext[0] + 3 * dx < px < ext[1] - 3 * dx and ext[2] + 3 * dx < py < ext[3] - 3 * dx):
                    continue
                e = _ias_directions(x, y, U, V, px, py, 1.5 * dx)
                if e is None:
                    continue
                d = 1.5 * dx
                pts = np.array([[px + d * e[0], py + d * e[1]], [px - d * e[0], py - d * e[1]]])
                ax.streamplot(x, y, U, V, start_points=pts, integration_direction="backward",
                              broken_streamlines=False, color=IAS_COLOR, linewidth=1.7, arrowstyle="-",
                              maxlength=8.0, zorder=3)
                n_ias += 1
            if n_ias:
                legend.append(Line2D([], [], color=IAS_COLOR, lw=1.7, label="interatomic surface (trace)"))
        note = (f"gradient paths of ρ in the plane, {int(seeds)} per nucleus (started {r0:.3g} "
                f"{'Å' if axis_unit == 'angstrom' else 'a₀'} from it, following −∇ρ)")
    else:
        lwf = 0.5 + 0.9 * (np.log10(np.maximum(mag, 1e-12)) - np.log10(max(np.percentile(mag, 5), 1e-12))) / max(
            np.log10(max(mag.max(), 1e-12)) - np.log10(max(np.percentile(mag, 5), 1e-12)), 1e-6)
        step = max(2, len(x) // 45)
        sel = np.zeros_like(mag, bool)
        sel[step // 2::step, step // 2::step] = True
        if rho is not None:
            sel &= rho > 2e-3                     # start inside the molecule, where L has structure
        start = np.column_stack((Xg[sel], Yg[sel]))
        kw = dict(start_points=start) if len(start) >= 8 else {}
        ax.streamplot(x, y, U, V, density=2.6, color="#2e3440", linewidth=np.clip(lwf, 0.35, 1.4) * 0.6,
                      arrowsize=0.6, zorder=2, **kw)
        legend.append(Line2D([], [], color="#2e3440", lw=0.8, label="field lines of ∇L"))
        note = "field lines of the in-plane gradient of L = −∇²ρ; they run up to the maxima of L (concentrations)"
    legend += draw_overlays(ax, ann, s, span, show_atoms=show_atoms, label_atoms=label_atoms, show_cps=show_cps,
                            label_cps=False, show_paths=show_paths, angstrom=True,
                            path_color="#111111", path_width=1.9)
    if show_paths and ann.get("paths"):
        legend.append(Line2D([], [], color="#111111", lw=1.9, label="bond paths"))
    legend += draw_lcps(ax, lcps, s)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    unit = "Å" if axis_unit == "angstrom" else r"$a_0$"
    ax.set_xlabel(unit); ax.set_ylabel(unit)
    ax.tick_params(direction="out", labelsize=8)
    if legend:
        ax.legend(handles=legend, loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92, borderpad=0.35,
                  handletextpad=0.4, labelspacing=0.3)
    if title is None:
        title = f"{VECTOR_FIELDS.get(field, field)} — {data.get('definition', '')}"
    if title:
        ax.set_title(title, fontsize=9)
    if footnote and note:
        fig.text(0.01, 0.005, note, fontsize=6.2, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return ax
