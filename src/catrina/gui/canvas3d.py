"""The 3D view of CATRINA: the molecular graph drawn like the engine's HTML viewer.

A painter's-algorithm renderer on QPainter (no OpenGL): shaded spheres for nuclei and critical
points, bond paths, critical rings, gradient-field layers (atomic basin paths, interatomic-surface
paths, rho = 0.001 envelopes), atomic Laplacian critical points, isosurfaces and Cartesian axes.
It needs nothing but Qt, so it works on any computer, remote desktop or virtual machine.

Mouse: left drag rotates, wheel zooms about the cursor, right drag / Shift+left / middle drag
pans, left click selects (the properties appear in the Selection panel), right click opens a menu
(copy coordinates or values, use as a plane point, centre, hide).
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QPolygonF,
                           QRadialGradient, QTransform)
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from catrina.gui import theme

BOHR_A = 0.529177210903
CP_TYPES = ("BCP", "RCP", "CCP")
CPCOL = {"BCP": "#2fb344", "RCP": "#e03131", "CCP": "#1c7ed6", "NNA": "#f2c200"}
AXCOL = ("#E5484D", "#30A46C", "#3E63DD")


def _qc(hex_or_color, alpha: float | None = None) -> QColor:
    c = QColor(hex_or_color)
    if alpha is not None:
        c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def _shade(hex_: str, f: float) -> QColor:
    c = QColor(hex_)
    return QColor(min(255, round(c.red() * f)), min(255, round(c.green() * f)), min(255, round(c.blue() * f)))


def _eig_frame(P: np.ndarray) -> np.ndarray:
    """Initial rotation: look along the axis of least spread of the nuclei."""
    if len(P) < 3:
        return np.eye(3)
    d = P - P.mean(axis=0)
    w, V = np.linalg.eigh(d.T @ d)
    e0, e1 = V[:, 2], V[:, 1]
    return np.array([e0, e1, np.cross(e0, e1)])


def _rot(axis: str, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class MoleculeView(QWidget):
    selected = Signal(object)            # dict of the picked object, or None
    plane_point = Signal(int, object)    # slot 1..3, xyz in angstrom
    message = Signal(str)
    contents_changed = Signal()          # data layers were added or removed

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self.results = None
        self.nodes: list = []
        self.cps: list = []
        self.paths: list = []
        self.rings: list = []
        self.flow = {"basin_paths": [], "ias_paths": [], "envelopes": [], "rho_iso": None}
        self.lcps: list = []                 # flattened atomic Laplacian CPs
        self.iso: list = []                  # meshes
        self.planes: list = []               # plane maps shown in place (textured, see add_plane)
        self._plane_quads: list = []
        self.show = {"atoms": True, "labels": True, "bond_paths": True, "BCP": True, "RCP": True, "CCP": True,
                     "NNA": True, "rings": True, "cp_labels": False, "basin_paths": False, "ias_paths": False,
                     "envelopes": False, "laplacian_cps": True, "isosurface": True, "cart_axes": False,
                     "triad": True, "planes": True}
        self.style = {"atom": 1.0, "cp": 1.0, "path": 1.0, "label": 1.0, "lcp": 1.0, "perspective": True,
                      "background": "theme", "env_style": "dots"}
        self.hidden_cps: set = set()
        self.hidden_atoms: set = set()
        self.flow_atoms: set = set()
        self.lcp_atoms: set = set()
        self.lcp_types = {"CC", "CD", "saddle(3,-1)", "saddle(3,+1)", "CC ring", "CD ring", "saddle ring"}
        self.sel = None
        self.R = np.eye(3)
        self.R0 = np.eye(3)
        self.cen = np.zeros(3)
        self.span = 3.0
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self._drag = None
        self._moved = False
        self._fast = False
        self._hits: list = []
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self._end_fast)

    # ------------------------------------------------------------------ data
    def clear(self):
        self.results = None
        self.nodes, self.cps, self.paths, self.rings, self.lcps, self.iso = [], [], [], [], [], []
        self.planes = []
        self.flow = {"basin_paths": [], "ias_paths": [], "envelopes": [], "rho_iso": None}
        self.sel = None
        self.update()

    def load(self, results):
        self.clear()
        self.results = results
        G = results.graph
        self.nodes = []
        for i, n in enumerate(G.get("nodes", [])):
            el = n.get("element", "X")
            self.nodes.append({"i": i, "label": n.get("label", f"{el}{i + 1}"), "element": el,
                               "color": n.get("color") or theme.element_color(el),
                               "pos": np.asarray(n["position_bohr"], float), "data": n,
                               "nna": el == "NNA"})
        self.cps = []
        for c in G.get("critical_points", []):
            t = c.get("type")
            if t in CP_TYPES:
                self.cps.append({"id": c["cp_id"], "type": t, "pos": np.asarray(c["position_bohr"], float),
                                 "data": c})
        self.paths = []
        for bp in G.get("bond_paths", []):
            pts = np.asarray(bp.get("points_bohr") or [], float).reshape(-1, 3)
            if len(pts) < 2:
                continue
            ends = [self.nodes[a] for a in (bp.get("atoms") or []) if isinstance(a, int) and a < len(self.nodes)]
            keep = np.ones(len(pts), bool)
            for n in ends:  # trim inside the atom spheres, as the HTML viewer does
                r = 0.30 * theme.covalent_radius(n["element"]) / BOHR_A
                keep &= np.linalg.norm(pts - n["pos"], axis=1) >= r
            self.paths.append({"pts": pts[keep] if keep.sum() >= 2 else pts, "style": bp.get("style", "solid"),
                               "bcp": bp.get("bcp"), "data": bp})
        self.rings = list(G.get("critical_rings", []) or [])
        F = G.get("flow") or {}
        self.flow = {"basin_paths": [(bp["atom"], np.asarray(bp["points_bohr"], float))
                                     for bp in F.get("basin_paths", []) if len(bp.get("points_bohr", [])) > 1],
                     "ias_paths": [(ip["atoms"], np.asarray(ip["points_bohr"], float))
                                   for ip in F.get("ias_paths", []) if len(ip.get("points_bohr", [])) > 1],
                     "envelopes": [(e["atom"], np.asarray(e["points_bohr"], float),
                                    np.asarray(e.get("triangles") or [], int).reshape(-1, 3))
                                   for e in F.get("envelopes", [])],
                     "rho_iso": F.get("rho_iso")}
        self.flow_atoms = set(F.get("selected_atoms", []) or range(len(self.nodes)))
        P = np.array([n["pos"] for n in self.nodes]) if self.nodes else np.zeros((1, 3))
        self.cen = P.mean(axis=0)
        span = max(1.8, float(np.max(np.linalg.norm(P - self.cen, axis=1))) + 0.9 if len(P) else 2.5)
        for _, pts, _ in self.flow["envelopes"]:
            if len(pts):
                span = max(span, 0.8 * float(np.max(np.linalg.norm(pts - self.cen, axis=1))))
        self.span = span
        self.R0 = _eig_frame(P)
        self.reset_view()
        self.set_laplacian_cps(results.laplacian_cps or {})
        self.contents_changed.emit()

    def load_geometry(self, symbols, coords_angstrom, bonds=()):
        """Show a bare geometry (molecule builder preview): nuclei and straight bonds."""
        self.clear()
        P = np.asarray(coords_angstrom, float).reshape(-1, 3) / BOHR_A
        self.nodes = [{"i": i, "label": f"{el}{i + 1}", "element": el, "color": theme.element_color(el), "pos": P[i],
                       "data": {"label": f"{el}{i + 1}", "element": el}, "nna": False} for i, el in enumerate(symbols)]
        for a, b in bonds:
            seg = np.linspace(P[a], P[b], 8)
            ra = 0.30 * theme.covalent_radius(symbols[a]) / BOHR_A
            rb = 0.30 * theme.covalent_radius(symbols[b]) / BOHR_A
            keep = (np.linalg.norm(seg - P[a], axis=1) >= ra) & (np.linalg.norm(seg - P[b], axis=1) >= rb)
            self.paths.append({"pts": seg[keep] if keep.sum() >= 2 else seg, "style": "solid", "bcp": None,
                               "data": {"atoms": [a, b]}})
        self.cen = P.mean(axis=0) if len(P) else np.zeros(3)
        self.span = max(1.8, float(np.max(np.linalg.norm(P - self.cen, axis=1))) + 0.9) if len(P) else 2.5
        self.R0 = _eig_frame(P)
        self.reset_view()
        self.contents_changed.emit()

    def set_laplacian_cps(self, atoms: dict):
        self.lcps = []
        for lab, rec in (atoms or {}).items():
            for c in rec.get("cps", []):
                item = {"id": c.get("id", ""), "atom": lab, "type": c.get("type", ""),
                        "pos": np.asarray(c["position_bohr"], float), "data": c, "circle": None}
                if c.get("degenerate") and c.get("ring_center_bohr") is not None and c.get("ring_radius_bohr"):
                    ctr = np.asarray(c["ring_center_bohr"], float)
                    nrm = np.asarray(c["ring_normal"], float)
                    nrm /= max(np.linalg.norm(nrm), 1e-12)
                    u = item["pos"] - ctr - np.dot(item["pos"] - ctr, nrm) * nrm
                    if np.linalg.norm(u) < 1e-9:
                        u = np.cross(nrm, [1.0, 0, 0] if abs(nrm[0]) < 0.9 else [0, 1.0, 0])
                    u /= np.linalg.norm(u)
                    v = np.cross(nrm, u)
                    t = np.linspace(0, 2 * np.pi, 73)
                    R = float(c["ring_radius_bohr"])
                    item["circle"] = ctr + R * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
                self.lcps.append(item)
        if not self.lcp_atoms or not (self.lcp_atoms & set(atoms or {})):
            self.lcp_atoms = set(atoms or {})
        self.update()
        self.contents_changed.emit()

    def set_isosurface(self, meshes: list):
        """meshes: [{'verts': (V,3) bohr, 'faces': (F,3), 'color': '#rrggbb', 'opacity': 0..1}]"""
        self.iso = meshes or []
        self.show["isosurface"] = True
        self.update()
        self.contents_changed.emit()

    def add_plane(self, data: dict, rgba, name: str, prop: str | None = None, opacity: float = 1.0):
        """Show a plane map in its place in the molecule.

        ``data``: the plane (frame, x_bohr, y_bohr, grids); ``rgba``: the picture of the map (ny, nx, 4)
        drawn over exactly [x_0, x_last] × [y_0, y_last], row 0 at y_last.  The plane is cut into
        tiles so that the atoms in front of and behind it are drawn in the right order."""
        import numpy as _np
        a = _np.ascontiguousarray(rgba, _np.uint8)
        Hh, Ww = a.shape[:2]
        img = QImage(a.data, Ww, Hh, 4 * Ww, QImage.Format_RGBA8888).copy()
        o = _np.asarray(data["origin_bohr"], float); u = _np.asarray(data["u"], float); v = _np.asarray(data["v"], float)
        x = _np.asarray(data["x_bohr"], float); y = _np.asarray(data["y_bohr"], float)
        nt = 12
        tiles = []
        xs = _np.linspace(0, Ww, nt + 1).round().astype(int)
        ys = _np.linspace(0, Hh, nt + 1).round().astype(int)
        for j in range(nt):
            for i in range(nt):
                px0, px1, py0, py1 = int(xs[i]), int(xs[i + 1]), int(ys[j]), int(ys[j + 1])
                if px1 <= px0 or py1 <= py0:
                    continue
                # one pixel of overlap hides the seams between (opaque) tiles
                ov = 1 if opacity >= 0.999 else 0
                qx1, qy1 = min(Ww, px1 + ov), min(Hh, py1 + ov)
                tiles.append((img.copy(px0, py0, qx1 - px0, qy1 - py0), (px0, py0, qx1, qy1)))
        def corner(px, py):
            xp = x[0] + (x[-1] - x[0]) * px / Ww
            yp = y[-1] - (y[-1] - y[0]) * py / Hh
            return o + xp * u + yp * v
        for t in self.planes:
            if t["name"] == name:
                self.planes.remove(t)
                break
        self.planes.append({"name": name, "data": data, "prop": prop, "tiles": tiles, "corner": corner,
                            "opacity": float(opacity), "visible": True, "W": Ww, "H": Hh})
        self.show["planes"] = True
        self.update()
        self.contents_changed.emit()

    def remove_plane(self, name=None):
        self.planes = [] if name is None else [t for t in self.planes if t["name"] != name]
        self.update()
        self.contents_changed.emit()

    def plane_values(self, plane: dict, px: float, py: float):
        """Plane coordinates, Cartesian point (bohr) and every grid value (bilinear) at a texture pixel."""
        d = plane["data"]
        x = np.asarray(d["x_bohr"], float); y = np.asarray(d["y_bohr"], float)
        xp = x[0] + (x[-1] - x[0]) * px / plane["W"]
        yp = y[-1] - (y[-1] - y[0]) * py / plane["H"]
        r = np.asarray(d["origin_bohr"], float) + xp * np.asarray(d["u"], float) + yp * np.asarray(d["v"], float)
        from catrina.planeio import grids as _grids
        vals = {}
        fi = (xp - x[0]) / (x[-1] - x[0]) * (len(x) - 1)
        fj = (yp - y[0]) / (y[-1] - y[0]) * (len(y) - 1)
        i0 = int(np.clip(np.floor(fi), 0, len(x) - 2)); j0 = int(np.clip(np.floor(fj), 0, len(y) - 2))
        tx, ty = fi - i0, fj - j0
        cache = plane.setdefault("_grids", None) or _grids(d)
        plane["_grids"] = cache
        for k, Z in cache.items():
            vals[k] = float((1 - tx) * (1 - ty) * Z[j0, i0] + tx * (1 - ty) * Z[j0, i0 + 1] +
                            (1 - tx) * ty * Z[j0 + 1, i0] + tx * ty * Z[j0 + 1, i0 + 1])
        return (xp, yp), r, vals

    def clear_isosurface(self):
        self.iso = []
        self.update()
        self.contents_changed.emit()

    # ------------------------------------------------------------------ settings
    def set_show(self, key: str, on: bool):
        self.show[key] = bool(on)
        self.update()

    def set_style(self, key: str, value):
        self.style[key] = value
        self.update()

    def reset_view(self):
        self.R = self.R0.copy()
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.update()

    def set_view(self, which: str):
        if which == "reset":
            return self.reset_view()
        frames = {"x": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float),
                  "y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
                  "z": np.eye(3)}
        if which == "iso":
            self.R = _rot("x", 0.6155) @ _rot("y", -math.pi / 4) @ frames["z"]
        else:
            self.R = frames[which]
        self.pan = [0.0, 0.0]
        self.update()

    def face_plane(self, u, v):
        u = np.asarray(u, float); v = np.asarray(v, float)
        w = np.cross(u, v)
        self.R = np.array([u / np.linalg.norm(u), v / np.linalg.norm(v), w / np.linalg.norm(w)])
        self.pan = [0.0, 0.0]
        self.update()

    def center_on(self, xyz_bohr):
        q = (np.asarray(xyz_bohr, float) - self.cen) @ self.R.T
        s = self._scale()
        self.pan = [-q[0] * s, q[1] * s]
        self.update()

    # ------------------------------------------------------------------ projection
    def _scale(self, W=None, H=None):
        W = W or self.width(); H = H or self.height()
        return self.zoom * 0.42 * min(W, H) / self.span

    def _project(self, P: np.ndarray, W: int, H: int, k: float = 1.0):
        """Screen x, y, depth z and local scale (pixels per bohr) of points P (N,3)."""
        P = np.asarray(P, float).reshape(-1, 3)
        Q = (P - self.cen) @ self.R.T
        s = self._scale(W / k, H / k) * k
        if self.style.get("perspective", True):
            persp = 1.0 / np.clip(1.0 - Q[:, 2] / (6.0 * self.span), 0.2, None)
        else:
            persp = np.ones(len(Q))
        x = W / 2 + self.pan[0] * k + Q[:, 0] * s * persp
        y = H / 2 + self.pan[1] * k - Q[:, 1] * s * persp
        return x, y, Q[:, 2], s * persp

    # ------------------------------------------------------------------ painting
    def _bg(self):
        b = self.style.get("background", "theme")
        if b == "black":
            return QColor("#000000"), True
        if b == "white":
            return QColor("#FFFFFF"), False
        c = theme.colors()
        dark = QColor(c.get("bg0", "#151518")).lightness() < 128
        return QColor("#151518" if dark else "#FFFFFF"), dark

    def paintEvent(self, ev):
        p = QPainter(self)
        try:
            self.render_scene(p, self.width(), self.height(), 1.0, collect_hits=True)
        finally:
            p.end()

    def render_scene(self, p: QPainter, W: int, H: int, k: float = 1.0, collect_hits=False, background=None):
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        bg, dark = self._bg()
        if background is not None:
            bg = QColor(background)
            dark = bg.lightness() < 128
        p.fillRect(QRectF(0, 0, W, H), bg)
        fg = QColor("#E8E6F0" if dark else "#1E1B2E")
        hits = []
        items = []                       # (z, seq, kind, payload)
        seq = [0]

        def push(z, kind, payload):
            seq[0] += 1
            items.append((float(z), seq[0], kind, payload))

        if not self.nodes:
            p.setPen(QColor("#888"))
            p.setFont(QFont(self.font().family(), int(11 * k)))
            p.drawText(QRectF(0, 0, W, H), Qt.AlignCenter, "Open a result (File ▸ Open) to see its molecular graph.")
            return
        st = self.style
        fast = self._fast and k == 1.0
        # objects lying in a shown plane map are drawn over it (as in AIMAll), not cut by its tiles
        _pl = [(np.asarray(t["data"]["origin_bohr"], float), np.asarray(t["data"].get("normal") or
                np.cross(t["data"]["u"], t["data"]["v"]), float)) for t in self.planes
               if t["visible"] and self.show.get("planes", True)]

        def lift(P):
            P = np.asarray(P, float).reshape(-1, 3)
            off = np.zeros(len(P))
            for o_, n_ in _pl:
                off = np.where(np.abs((P - o_) @ n_) < 0.6, 1e6, off)
            return off

        def line_color(hex_, a):
            c = QColor(hex_)
            if not dark and c.red() + c.green() + c.blue() > 660:
                c = QColor(150, 150, 150)
            c.setAlphaF(a)
            return c

        def polyline(P, col, lw, a, dashed=False, step=1):
            if fast and step == 1 and len(P) > 12:
                P = P[::2]
            x, y, z, _ = self._project(P, W, H, k)
            poly = QPolygonF([QPointF(a_, b_) for a_, b_ in zip(x.tolist(), y.tolist())])
            push(float(np.mean(z)), "poly", (poly, line_color(col, a), lw * k, dashed))

        # gradient-field layers
        fa = self.flow_atoms
        if self.show["basin_paths"]:
            for a, pts in self.flow["basin_paths"]:
                if a in fa:
                    polyline(pts, self.nodes[a]["color"], 0.8 * st["path"], 0.85)
        if self.show["ias_paths"]:
            for ats, pts in self.flow["ias_paths"]:
                a = next((x for x in ats if x in fa), None)
                if a is not None:
                    polyline(pts, self.nodes[a]["color"], 1.0 * st["path"], 0.95)
        if self.show["envelopes"]:
            est = st.get("env_style", "dots")
            for a, pts, tris in self.flow["envelopes"]:
                if a not in fa or not len(pts):
                    continue
                col = self.nodes[a]["color"]
                x, y, z, _ = self._project(pts, W, H, k)
                if est != "dots" and len(tris) and not fast:
                    glass = est == "glass"
                    Q = (pts - self.cen) @ self.R.T
                    A_, B_, C_ = Q[tris[:, 0]], Q[tris[:, 1]], Q[tris[:, 2]]
                    nrm = np.cross(B_ - A_, C_ - A_)
                    ln = np.linalg.norm(nrm, axis=1) + 1e-30
                    nz = nrm[:, 2] / ln
                    zt = z[tris].mean(axis=1)
                    for t in range(len(tris)):
                        if not glass and nz[t] <= 0:
                            continue
                        i0, i1, i2 = tris[t]
                        poly = QPolygonF([QPointF(x[i0], y[i0]), QPointF(x[i1], y[i1]), QPointF(x[i2], y[i2])])
                        c = _shade(col, 0.35 + 0.65 * abs(nz[t]))
                        c.setAlphaF(0.45 if glass else 0.92)
                        push(zt[t], "tri", (poly, c, not glass))
                else:
                    # dots, grouped in depth slabs so the spheres occlude them correctly
                    order = np.argsort(z)
                    for chunk in np.array_split(order, max(1, min(16, len(order) // 50 or 1))):
                        if len(chunk):
                            push(float(z[chunk].mean()), "dots",
                                 (x[chunk].tolist(), y[chunk].tolist(), line_color(col, 0.9), 2.2 * k))
        # bond paths, per segment (correct occlusion with the spheres)
        if self.show["bond_paths"]:
            for bp in self.paths:
                x, y, z, _ = self._project(bp["pts"], W, H, k)
                if _pl:
                    z = z + lift(bp["pts"])
                dashed = bp["style"] == "dashed"
                for i in range(len(x) - 1):
                    push((z[i] + z[i + 1]) / 2, "seg", (x[i], y[i], x[i + 1], y[i + 1], QColor("#8a6a48"),
                                                       (1.7 if dashed else 2.4) * st["path"] * k, dashed))
        # critical rings of rho (linear molecules)
        if self.show["rings"]:
            for cr in self.rings:
                col = CPCOL["BCP"] if cr.get("kind") == "saddle ring" else (
                    CPCOL["CCP"] if cr.get("kind") == "ring of minima" else "#f2c200")
                C = np.asarray(cr.get("circle_bohr") or [], float).reshape(-1, 3)
                if not len(C):
                    continue
                x, y, z, _ = self._project(C, W, H, k)
                n = len(x)
                for i in range(n):
                    j = (i + 1) % n
                    push((z[i] + z[j]) / 2 + 1e-6, "seg", (x[i], y[i], x[j], y[j], QColor(col), 2.6 * k, False))
                if collect_hits:
                    for i in range(0, n, 6):
                        hits.append((x[i], y[i], 5 * k, z[i], {"kind": "ring", "label": cr.get("id", "ring"),
                                                              "xyz": np.asarray(C[i]) * BOHR_A, "data": cr}))
        # nuclei (and non-nuclear attractors)
        if self.show["atoms"] or self.show["NNA"]:
            P = np.array([n["pos"] for n in self.nodes])
            x, y, z, s = self._project(P, W, H, k)
            if _pl:
                z = z + lift(P)
            for n, xi, yi, zi, si in zip(self.nodes, x, y, z, s):
                if n["label"] in self.hidden_atoms:
                    continue
                if n["nna"] and not self.show["NNA"]:
                    continue
                if not n["nna"] and not self.show["atoms"]:
                    continue
                r = max(4 * k, 0.30 * st["atom"] * theme.covalent_radius(n["element"]) / BOHR_A * si)
                col = CPCOL["NNA"] if n["nna"] else n["color"]
                push(zi, "sphere", (xi, yi, r, col, n["label"] if self.show["labels"] else None))
                hits.append((xi, yi, r, zi, {"kind": "NNA" if n["nna"] else "atom", "label": n["label"],
                                             "xyz": n["pos"] * BOHR_A, "data": n["data"], "index": n["i"]}))
        # critical points of rho
        vis = [c for c in self.cps if self.show.get(c["type"], True) and c["id"] not in self.hidden_cps]
        if vis:
            x, y, z, s = self._project(np.array([c["pos"] for c in vis]), W, H, k)
            if _pl:
                z = z + lift(np.array([c["pos"] for c in vis]))
            for c, xi, yi, zi, si in zip(vis, x, y, z, s):
                r = max(3 * k, 0.075 * st["cp"] * si)
                push(zi + 1e-6, "cp", (xi, yi, r, CPCOL[c["type"]], c["id"] if self.show["cp_labels"] else None))
                hits.append((xi, yi, r + 3 * k, zi, {"kind": c["type"], "label": c["id"], "xyz": c["pos"] * BOHR_A,
                                                     "data": c["data"]}))
        # atomic Laplacian critical points
        if self.show["laplacian_cps"] and self.lcps:
            vis = [c for c in self.lcps if c["atom"] in self.lcp_atoms and c["type"] in self.lcp_types]
            for c in vis:
                col = theme.LCP_COLORS.get(c["type"], "#AAAAAA")
                if c["circle"] is not None:
                    x, y, z, _ = self._project(c["circle"], W, H, k)
                    for i in range(len(x) - 1):
                        push((z[i] + z[i + 1]) / 2, "seg", (x[i], y[i], x[i + 1], y[i + 1], QColor(col),
                                                           2.0 * st["lcp"] * k, False))
                    for i in range(0, len(x), 9):
                        hits.append((x[i], y[i], 5 * k, z[i], {"kind": "laplacian_cp", "label": c["id"],
                                                              "xyz": c["circle"][i] * BOHR_A, "data": c["data"],
                                                              "atom": c["atom"]}))
                    continue
                x, y, z, s = self._project(c["pos"][None, :], W, H, k)
                if _pl:
                    z = z + lift(c["pos"][None, :])
                big = c["type"] in ("CC", "saddle(3,+1)")
                r = max((3.2 if big else 2.5) * k, (0.060 if big else 0.042) * st["lcp"] * s[0])
                push(z[0] + 2e-6, "lcp", (x[0], y[0], r, col))
                hits.append((x[0], y[0], r + 3 * k, z[0], {"kind": "laplacian_cp", "label": c["id"],
                                                          "xyz": c["pos"] * BOHR_A, "data": c["data"],
                                                          "atom": c["atom"]}))
        # isosurfaces
        if self.show["isosurface"] and self.iso:
            for m in self.iso:
                V, Fc = m["verts"], m["faces"]
                if not len(Fc):
                    continue
                if fast and len(Fc) > 6000:
                    Fc = Fc[:: max(2, len(Fc) // 6000)]
                x, y, z, _ = self._project(V, W, H, k)
                Q = (V - self.cen) @ self.R.T
                A_, B_, C_ = Q[Fc[:, 0]], Q[Fc[:, 1]], Q[Fc[:, 2]]
                nrm = np.cross(B_ - A_, C_ - A_)
                nz = np.abs(nrm[:, 2]) / (np.linalg.norm(nrm, axis=1) + 1e-30)
                zt = z[Fc].mean(axis=1)
                lam = 0.30 + 0.70 * nz
                op = float(m.get("opacity", 0.6))
                base = m.get("color", "#FF8A1F")
                lv = np.clip((lam * 15).astype(int), 0, 15)
                cache = {}
                for t in range(len(Fc)):
                    i0, i1, i2 = Fc[t]
                    c = cache.get(lv[t])
                    if c is None:
                        c = _shade(base, 0.30 + 0.70 * lv[t] / 15.0 + 0.15)
                        c.setAlphaF(op)
                        cache[lv[t]] = c
                    poly = QPolygonF([QPointF(x[i0], y[i0]), QPointF(x[i1], y[i1]), QPointF(x[i2], y[i2])])
                    push(zt[t], "tri", (poly, c, op > 0.97))
        # plane maps in place (tiles sorted with everything else)
        plane_quads = []
        if self.show.get("planes", True) and self.planes:
            for pl in self.planes:
                if not pl["visible"]:
                    continue
                for tile, (px0, py0, px1, py1) in pl["tiles"]:
                    C = np.array([pl["corner"](px0, py0), pl["corner"](px1, py0), pl["corner"](px1, py1),
                                  pl["corner"](px0, py1)])
                    x, y, z, _ = self._project(C, W, H, k)
                    dst = QPolygonF([QPointF(x[i], y[i]) for i in range(4)])
                    src = QPolygonF([QPointF(0, 0), QPointF(px1 - px0, 0), QPointF(px1 - px0, py1 - py0),
                                     QPointF(0, py1 - py0)])
                    tr = QTransform()
                    if not QTransform.quadToQuad(src, dst, tr):
                        continue
                    push(float(z.mean()), "img", (tile, tr, pl["opacity"]))
                    if collect_hits:
                        plane_quads.append((dst, tr, pl, px0, py0, float(z.mean())))
        if collect_hits:
            self._plane_quads = plane_quads
        # Cartesian axes through the origin
        if self.show["cart_axes"]:
            Lb = max(2.0, 1.15 * (self.span + float(np.linalg.norm(self.cen))))
            for ax in range(3):
                e = np.zeros(3); e[ax] = 1.0
                pts = np.outer(np.linspace(-Lb, Lb, 41), e)
                x, y, z, _ = self._project(pts, W, H, k)
                for i in range(40):
                    push((z[i] + z[i + 1]) / 2, "seg", (x[i], y[i], x[i + 1], y[i + 1], _qc(AXCOL[ax], 0.85),
                                                       1.4 * k, False))
                nt = int(Lb * BOHR_A)
                tick = np.array([j / BOHR_A for j in range(-nt, nt + 1) if j != 0])
                tp = np.outer(tick, e)
                tx, ty, tz, _ = self._project(tp, W, H, k)
                for j in range(len(tick)):
                    push(tz[j], "tick", (tx[j], ty[j], f"{tick[j] * BOHR_A:.0f}", _qc(AXCOL[ax]), k))
                ex, ey, ez, _ = self._project(np.array([Lb * e]), W, H, k)
                push(ez[0], "axlab", (ex[0], ey[0], "xyz"[ax] + " (Å)", _qc(AXCOL[ax]), k))
        # draw back to front
        items.sort(key=lambda t: (t[0], t[1]))
        font = QFont(self.font().family())
        font.setPixelSize(max(6, int(12 * st["label"] * k)))
        small = QFont(self.font().family())
        small.setPixelSize(max(6, int(10 * st["label"] * k)))
        pen_dark = QPen(QColor(0, 0, 0, 85), 1.0 * k)
        for _z, _s, kind, d in items:
            if kind == "img":
                tile, tr, op = d
                p.save()
                p.setRenderHint(QPainter.SmoothPixmapTransform, not fast)
                p.setOpacity(op)
                p.setTransform(tr, True)
                p.drawImage(QPointF(0, 0), tile)
                p.restore()
                continue
            if kind == "poly":
                poly, col, lw, dashed = d
                pen = QPen(col, lw)
                pen.setJoinStyle(Qt.RoundJoin); pen.setCapStyle(Qt.RoundCap)
                if dashed:
                    pen.setStyle(Qt.DashLine)
                p.setPen(pen); p.setBrush(Qt.NoBrush)
                p.drawPolyline(poly)
            elif kind == "seg":
                x0, y0, x1, y1, col, lw, dashed = d
                pen = QPen(col, lw)
                pen.setCapStyle(Qt.FlatCap if dashed else Qt.RoundCap)
                if dashed:
                    pen.setDashPattern([6 / max(lw, 0.5) * k, 5 / max(lw, 0.5) * k])
                p.setPen(pen)
                p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
            elif kind == "tri":
                poly, col, edge = d
                p.setBrush(QBrush(col))
                p.setPen(QPen(col, 0.7 * k) if edge else Qt.NoPen)
                p.drawPolygon(poly)
            elif kind == "dots":
                xs, ys, col, sz = d
                p.setPen(Qt.NoPen); p.setBrush(QBrush(col))
                h = sz / 2
                for a_, b_ in zip(xs, ys):
                    p.drawRect(QRectF(a_ - h, b_ - h, sz, sz))
            elif kind in ("sphere", "lcp", "cp"):
                if kind == "sphere":
                    xx, yy, r, col, lab = d
                elif kind == "cp":
                    xx, yy, r, col, lab = d
                else:
                    xx, yy, r, col = d
                    lab = None
                g = QRadialGradient(QPointF(xx, yy), r, QPointF(xx - r / 3, yy - r / 3), r / 6)
                if kind == "cp":
                    g.setColorAt(0, _shade(col, 1.35)); g.setColorAt(1, _shade(col, 0.85))
                else:
                    g.setColorAt(0, _shade(col, 1.6)); g.setColorAt(1, _shade(col, 0.75))
                p.setBrush(QBrush(g))
                p.setPen(pen_dark)
                p.drawEllipse(QPointF(xx, yy), r, r)
                if lab:
                    if kind == "sphere":
                        p.setFont(font); p.setPen(fg)
                        p.drawText(QPointF(xx + r + 2 * k, yy - r / 2), lab)
                    else:
                        p.setFont(small); p.setPen(QColor(col))
                        p.drawText(QPointF(xx + r + 2 * k, yy + r + 8 * k), lab)
            elif kind == "tick":
                xx, yy, txt, col, kk = d
                p.setPen(QPen(col, 1.2 * kk)); p.setBrush(QBrush(col))
                p.drawEllipse(QPointF(xx, yy), 1.8 * kk, 1.8 * kk)
                p.setFont(small)
                p.drawText(QPointF(xx + 3 * kk, yy - 3 * kk), txt)
            elif kind == "axlab":
                xx, yy, txt, col, kk = d
                p.setFont(font); p.setPen(col)
                p.drawText(QPointF(xx + 4 * kk, yy - 4 * kk), txt)
        # selection highlight
        if self.sel is not None:
            x, y, _, _ = self._project(np.asarray(self.sel["xyz"], float)[None, :] / BOHR_A, W, H, k)
            r0 = 0
            for hx, hy, hr, _hz, o in hits:
                if o is self.sel or (o.get("label") == self.sel.get("label") and o.get("kind") == self.sel.get("kind")):
                    r0 = hr
                    break
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(theme.colors()["accent"]), 2.2 * k))
            p.drawEllipse(QPointF(x[0], y[0]), r0 + 5 * k, r0 + 5 * k)
        # orientation triad
        if self.show["triad"]:
            ox, oy, L = 38 * k, H - 38 * k, 24 * k
            p.setFont(small)
            for ax in range(3):
                v = self.R[:, ax]
                p.setPen(QPen(QColor(AXCOL[ax]), 2.0 * k))
                p.drawLine(QPointF(ox, oy), QPointF(ox + v[0] * L, oy - v[1] * L))
                p.drawText(QPointF(ox + v[0] * (L + 7 * k) - 3 * k, oy - v[1] * (L + 7 * k) + 4 * k), "xyz"[ax])
        if collect_hits:
            self._hits = hits

    # ------------------------------------------------------------------ export
    def grab_image(self, scale: float = 3.0, background=None) -> QImage:
        W, H = int(self.width() * scale), int(self.height() * scale)
        img = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        try:
            self.render_scene(p, W, H, scale, background=background)
        finally:
            p.end()
        img.setDotsPerMeterX(int(300 / 0.0254)); img.setDotsPerMeterY(int(300 / 0.0254))
        return img

    def screenshot(self, path, scale=3.0):
        return self.grab_image(scale).save(str(path))

    # ------------------------------------------------------------------ interaction
    def _pick(self, pos):
        cand = [(hz, o) for hx, hy, hr, hz, o in self._hits if math.hypot(hx - pos.x(), hy - pos.y()) <= hr]
        if not cand:
            return self._pick_plane(pos)
        return max(cand, key=lambda t: t[0])[1]

    def _pick_plane(self, pos):
        """The point of a plane map under the cursor (front-most), with every value there."""
        best = None
        for dst, tr, pl, px0, py0, z in self._plane_quads:
            if dst.containsPoint(pos, Qt.OddEvenFill) and (best is None or z > best[-1]):
                best = (tr, pl, px0, py0, z)
        if best is None:
            return None
        tr, pl, px0, py0, _z = best
        inv, ok = tr.inverted()
        if not ok:
            return None
        q = inv.map(pos)
        (xp, yp), r, vals = self.plane_values(pl, px0 + q.x(), py0 + q.y())
        return {"kind": "plane_point", "label": pl["name"], "xyz": r * BOHR_A,
                "data": {"plane_xy_bohr": (xp, yp), "values": vals, "prop": pl.get("prop"),
                         "definition": pl["data"].get("definition", "")}}

    def select(self, o):
        self.sel = o
        self.selected.emit(o)
        self.update()

    def select_label(self, kind: str, label: str):
        for _x, _y, _r, _z, o in self._hits:
            if o.get("label") == label and (kind is None or o.get("kind") == kind):
                self.select(o)
                return True
        return False

    def mousePressEvent(self, ev):
        self._drag = (ev.position(), ev.button(), bool(ev.modifiers() & Qt.ShiftModifier))
        self._moved = False

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self._drag is not None:
            p0, btn, shift = self._drag
            dx, dy = pos.x() - p0.x(), pos.y() - p0.y()
            if not self._moved and abs(dx) + abs(dy) < 3:
                return
            self._moved = True
            self._drag = (pos, btn, shift)
            self._fast = True
            if btn in (Qt.RightButton, Qt.MiddleButton) or shift:
                self.pan[0] += dx; self.pan[1] += dy
                self.setCursor(Qt.ClosedHandCursor)
            else:
                self.R = _rot("y", dx * 0.01) @ _rot("x", dy * 0.01) @ self.R
                self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        o = self._pick(pos)
        if o is not None:
            QToolTip.showText(ev.globalPosition().toPoint(), _tip(o), self)
            self.setCursor(Qt.PointingHandCursor)
        else:
            QToolTip.hideText()
            self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, ev):
        drag, moved = self._drag, self._moved
        self._drag = None
        self.setCursor(Qt.ArrowCursor)
        if moved:
            self._idle.start(120)
            return
        if drag is None:
            return
        o = self._pick(ev.position())
        if drag[1] == Qt.LeftButton:
            self.select(o)
            if o is not None:
                QToolTip.showText(ev.globalPosition().toPoint(), _tip(o), self)
        elif drag[1] == Qt.RightButton:
            self._menu(o, ev.globalPosition().toPoint())

    def _end_fast(self):
        self._fast = False
        self.update()

    def wheelEvent(self, ev):
        f = math.exp(ev.angleDelta().y() / 120.0 * 0.12)
        z = min(60.0, max(0.05, self.zoom * f))
        f = z / self.zoom
        d = ev.position()
        cx, cy = d.x() - self.width() / 2, d.y() - self.height() / 2
        self.pan = [cx - (cx - self.pan[0]) * f, cy - (cy - self.pan[1]) * f]
        self.zoom = z
        self._fast = True
        self._idle.start(150)
        self.update()

    def keyPressEvent(self, ev):
        k = ev.key()
        step = 0.08
        if k == Qt.Key_Left:
            self.R = _rot("y", -step) @ self.R
        elif k == Qt.Key_Right:
            self.R = _rot("y", step) @ self.R
        elif k == Qt.Key_Up:
            self.R = _rot("x", -step) @ self.R
        elif k == Qt.Key_Down:
            self.R = _rot("x", step) @ self.R
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom *= 1.15
        elif k == Qt.Key_Minus:
            self.zoom /= 1.15
        elif k in (Qt.Key_R, Qt.Key_Home):
            self.reset_view(); return
        else:
            return super().keyPressEvent(ev)
        self.update()

    def _menu(self, o, gpos):
        m = QMenu(self)
        if o is not None:
            x = np.asarray(o["xyz"], float)
            m.addSection(o.get("label", ""))
            m.addAction("Copy coordinates (Å)", lambda: self._copy(f"{x[0]:.6f} {x[1]:.6f} {x[2]:.6f}"))
            m.addAction("Copy coordinates (bohr)", lambda: self._copy(" ".join(f"{v / BOHR_A:.6f}" for v in x)))
            m.addAction("Copy all values", lambda: self._copy(_tip(o, full=True)))
            m.addSeparator()
            for k_ in (1, 2, 3):
                m.addAction(f"Use as plane point {k_}", lambda k_=k_: self.plane_point.emit(k_, x.tolist()))
            m.addSeparator()
            m.addAction("Centre the view here", lambda: self.center_on(x / BOHR_A))
            if o["kind"] in CP_TYPES:
                m.addAction(f"Hide {o['label']}", lambda: (self.hidden_cps.add(o["label"]), self.contents_changed.emit(),
                                                           self.update()))
            if o["kind"] == "plane_point":
                m.addAction(f"Remove the plane {o['label']}", lambda: self.remove_plane(o["label"]))
            if o["kind"] == "laplacian_cp":
                m.addAction(f"Show only the Laplacian CPs of {o['atom']}",
                            lambda: (setattr(self, "lcp_atoms", {o["atom"]}), self.contents_changed.emit(), self.update()))
        else:
            m.addAction("Reset view", self.reset_view)
            for w in ("x", "y", "z"):
                m.addAction(f"Look along {w}", lambda w=w: self.set_view(w))
            m.addAction("Copy image", lambda: QGuiApplication.clipboard().setImage(self.grab_image(2.0)))
            if self.planes:
                m.addAction("Remove all plane maps", lambda: self.remove_plane(None))
        m.exec(gpos)

    def _copy(self, text):
        QGuiApplication.clipboard().setText(text)
        self.message.emit("Copied: " + (text if len(text) < 80 else text[:77] + "…"))


def _fmt(v, f=".6g"):
    try:
        return format(float(v), f)
    except (TypeError, ValueError):
        return str(v)


def _tip(o: dict, full: bool = False) -> str:
    """Short text of a picked object (tooltip) or all its values (clipboard)."""
    x = np.asarray(o["xyz"], float)
    d = o.get("data") or {}
    lines = [f"{o.get('label', '')}"]
    kind = o.get("kind")
    if kind in CP_TYPES:
        lines[0] += f"  {theme.CP_NAMES.get(kind, kind)}" + (f"  {d.get('bond')}" if d.get("bond") else "")
    elif kind == "laplacian_cp":
        lines[0] += f"  {theme.LCP_SHORT.get(d.get('type'), d.get('type'))} of {o.get('atom')}"
    lines.append(f"x, y, z = {x[0]:.5f}, {x[1]:.5f}, {x[2]:.5f} Å")
    if kind in CP_TYPES:
        lines.append(f"ρ = {_fmt(d.get('rho'))} au   ∇²ρ = {_fmt(d.get('laplacian'))} au")
        if d.get("ellipticity") is not None:
            lines.append(f"ε = {_fmt(d.get('ellipticity'), '.4f')}   H = {_fmt(d.get('H_total_energy_local_virial_NR'))} au")
        if full:
            for k in ("eigenvalues", "G_lagrangian_kinetic", "K_hamiltonian_kinetic", "V_potential_local_virial_NR",
                      "abs_V_over_G", "interaction_class", "bond_path_length_bohr"):
                if d.get(k) is not None:
                    lines.append(f"{k} = {d[k]}")
    elif kind == "laplacian_cp":
        lines.append(f"r = {_fmt(d.get('r_bohr'), '.4f')} bohr   L = −∇²ρ = {_fmt(d.get('L_au'))} au")
        if full and d.get("hessian_L_eigenvalues"):
            lines.append("Hessian of L: " + ", ".join(_fmt(v, ".4g") for v in d["hessian_L_eigenvalues"]))
    elif kind in ("atom", "NNA"):
        if full:
            lines.append(f"x, y, z = {x[0] / BOHR_A:.6f}, {x[1] / BOHR_A:.6f}, {x[2] / BOHR_A:.6f} bohr")
    elif kind == "plane_point":
        vals = d.get("values") or {}
        order = [d.get("prop")] + [k_ for k_ in vals if k_ != d.get("prop")]
        for k_ in [k_ for k_ in order if k_ in vals][: (99 if full else 4)]:
            lines.append(f"{k_} = {_fmt(vals[k_])} au")
    elif kind == "ring":
        lines.append(f"{d.get('kind')}  radius {float(d.get('radius_bohr', 0)) * BOHR_A:.4f} Å   ρ = {_fmt(d.get('rho'))}")
    if not full:
        lines.append("(click for all values; right click for more)")
    return "\n".join(lines)
