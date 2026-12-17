"""Selection panel: every value of the atom, critical point or Laplacian CP clicked in the 3D view,
with an explanation on each row (hover) and buttons to copy them."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from catrina import helptext
from catrina.gui import theme

BOHR_A = 0.529177210903


def _f(v, fmt=".6g"):
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return "" if v is None else str(v)


def describe_rows(o: dict | None, results=None):
    """(title, help key of the title, [(property, value, help key)])."""
    if o is None:
        return "", None, []
    x = np.asarray(o["xyz"], float)
    d = o.get("data") or {}
    rows = [("x, y, z (Å)", f"{x[0]:.6f}, {x[1]:.6f}, {x[2]:.6f}", None),
            ("x, y, z (bohr)", f"{x[0] / BOHR_A:.6f}, {x[1] / BOHR_A:.6f}, {x[2] / BOHR_A:.6f}", None)]
    kind = o.get("kind")
    title, hk = o.get("label", ""), None
    if kind in ("atom", "NNA"):
        title, hk = (f"Atom {o['label']}", None) if kind == "atom" else (f"Non-nuclear attractor {o['label']}", "NNA")
        p = (results.atoms_props.get(o["label"]) if results is not None else None) or {}
        for key, lab, hkey in (("charge_e", "Atomic charge q(A) (e)", "charge_e"),
                               ("population_e", "Electron population N(A) (e)", "population_e"),
                               ("LI", "Localization index λ(A)", "LI"),
                               ("percent_loc", "Electrons localized (%)", "LI"),
                               ("DI_sum", "Σ δ(A,B), electrons shared", "DI_sum"),
                               ("volume_rho_0p001_bohr3", "Volume V(A), ρ ≥ 0.001 au (bohr³)", "volume_rho001"),
                               ("G_A", "Kinetic energy G(A) (Eₕ)", "G"),
                               ("mu_total_magnitude", "Atomic dipole |μ(A)| (au)", None),
                               ("rho_nucleus", "ρ at the nucleus (au)", "rho"),
                               ("DelSqRho_integral", "∫∇²ρ over the basin (≈0 if converged)", "laplacian")):
            if isinstance(p.get(key), float):
                rows.append((lab, _f(p[key], ".6f"), hkey))
        if results is not None and results.pairs and kind == "atom":
            idx = o.get("index")
            pr = []
            for r in results.pairs:
                i, j = int(r.get("atom_i", -1)), int(r.get("atom_j", -1))
                if idx in (i, j):
                    other = j if i == idx else i
                    lab = results.nodes[other]["label"] if other < len(results.nodes) else str(other)
                    pr.append((float(r.get("DI", 0.0)), lab))
            for di, lab in sorted(pr, reverse=True)[:8]:
                rows.append((f"δ({o['label']},{lab}) delocalization index", _f(di, ".4f"), "DI_sum"))
        if not p:
            rows.append(("Basin properties", "not integrated (topology-only run)", None))
    elif kind in ("BCP", "RCP", "CCP"):
        title, hk = f"{theme.CP_NAMES[kind]} {o['label']}", kind
        if d.get("bond"):
            rows.append(("Bond", d["bond"], "bond_path"))
        for key, lab, hkey in (("rho", "ρ (au)", "rho"), ("laplacian", "∇²ρ (au)", "laplacian"),
                               ("ellipticity", "Ellipticity ε", "ellipticity"),
                               ("G_lagrangian_kinetic", "G (au)", "G"), ("K_hamiltonian_kinetic", "K (au)", "K"),
                               ("V_potential_local_virial_NR", "V (au)", "V"),
                               ("H_total_energy_local_virial_NR", "H = G + V (au)", "H"),
                               ("abs_V_over_G", "|V|/G", "abs_V_over_G"), ("G_over_rho", "G/ρ (Eₕ/e)", "G"),
                               ("H_over_rho", "H/ρ (Eₕ/e)", "H"),
                               ("rho_small_component", "ρ of the small component (au)", "rho"),
                               ("bond_path_length_bohr", "Bond path length (bohr)", "bond_path"),
                               ("geometric_bond_length_bohr", "Internuclear distance (bohr)", None)):
            v = d.get(key)
            if isinstance(v, (int, float)):
                rows.append((lab, _f(v), hkey))
        if d.get("eigenvalues"):
            rows.append(("Curvatures λ₁, λ₂, λ₃", ", ".join(_f(v, ".5g") for v in d["eigenvalues"]), "eigenvalues"))
        if d.get("interaction_class"):
            rows.append(("Interaction (from ∇²ρ, H, |V|/G)", str(d["interaction_class"]), "abs_V_over_G"))
    elif kind == "laplacian_cp":
        t = d.get("type")
        title, hk = f"{theme.LCP_SHORT.get(t, t)} of {o.get('atom', '')} — {o['label']}", theme.LCP_HELP.get(t)
        rows += [("Type", theme.LCP_NAMES.get(t, t), theme.LCP_HELP.get(t)),
                 ("Bonded / nonbonded", str(d.get("bonding") or "—"), "LCP_CC"),
                 ("Distance to the nucleus (bohr)", _f(d.get("r_bohr"), ".5f"), None),
                 ("Distance to the nucleus (Å)", _f(float(d.get("r_bohr") or 0) * BOHR_A, ".5f"), None),
                 ("L = −∇²ρ (au)", _f(d.get("L_au")), "neg_laplacian"),
                 ("∇²ρ (e Å⁻⁵)", _f(-float(d.get("L_e_per_A5") or 0), ".5g"), "laplacian"),
                 ("ρ (au)", _f(d.get("rho_au")), "rho")]
        if d.get("hessian_L_eigenvalues"):
            rows.append(("Curvatures of L", ", ".join(_f(v, ".4g") for v in d["hessian_L_eigenvalues"]), None))
        if d.get("nearest_bond"):
            rows.append(("Nearest bond", f"{d['nearest_bond']['atom']} at {float(d['nearest_bond']['angle_deg']):.1f}°", None))
        if d.get("degenerate"):
            rows.append(("Ring radius (Å)", _f(float(d.get("ring_radius_bohr") or 0) * BOHR_A, ".5f"), "LCP_ring"))
    elif kind == "plane_point":
        title, hk = f"Point of the plane map {o['label']}", None
        xp, yp = d.get("plane_xy_bohr") or (0.0, 0.0)
        rows.append(("Plane", str(d.get("definition") or ""), None))
        rows.append(("In-plane u, v (Å)", f"{xp * BOHR_A:.5f}, {yp * BOHR_A:.5f}", None))
        names = {"rho": ("ρ (au)", "rho"), "laplacian": ("∇²ρ (au)", "laplacian"),
                 "neg_laplacian": ("L = −∇²ρ (au)", "neg_laplacian"), "grad_norm": ("|∇ρ| (au)", "grad_norm"),
                 "G": ("G (au)", "G"), "K": ("K (au)", "K"), "V": ("V (au)", "V"), "H": ("H (au)", "H"),
                 "ELF": ("ELF", "ELF"), "grad_u": ("∂ρ/∂u (au)", "grad_norm"), "grad_v": ("∂ρ/∂v (au)", "grad_norm")}
        for k_, val in (d.get("values") or {}).items():
            lab, hkey = names.get(k_, (k_, None))
            rows.append((lab, _f(val), hkey))
        rows.append(("Note", "bilinear interpolation of the plane grid", None))
    elif kind == "ring":
        title, hk = f"Critical ring {o['label']}", "critical_ring"
        rows += [("Kind", str(d.get("kind")), "critical_ring"),
                 ("Radius (Å)", _f(float(d.get("radius_bohr") or 0) * BOHR_A, ".5f"), None),
                 ("ρ (au)", _f(d.get("rho")), "rho"), ("∇²ρ (au)", _f(d.get("laplacian")), "laplacian")]
    return title, hk, rows


class SelectionPanel(QWidget):
    plane_point = Signal(int, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.obj = None
        self.results = None
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel("Click an atom, a critical point or a Laplacian critical point in the 3D view.")
        self.title.setWordWrap(True)
        self.title.setTextFormat(Qt.RichText)
        v.addWidget(self.title)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Property", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setWordWrap(True)
        v.addWidget(self.table, 1)
        self.help = QLabel("")
        self.help.setWordWrap(True)
        self.help.setTextFormat(Qt.RichText)
        self.help.setProperty("role", "hint")
        v.addWidget(self.help)
        h = QHBoxLayout()
        self.copy_xyz = QPushButton("Copy x, y, z (Å)")
        self.copy_xyz.clicked.connect(lambda: self._copy(0))
        self.copy_all = QPushButton("Copy all values")
        self.copy_all.clicked.connect(lambda: self._copy(None))
        self.to_plane = QPushButton("Use in a plane ▾")
        m = QMenu(self.to_plane)
        for k in (1, 2, 3):
            m.addAction(f"as point {k}", lambda k=k: self.obj and self.plane_point.emit(k, list(map(float, self.obj["xyz"]))))
        self.to_plane.setMenu(m)
        for b in (self.copy_xyz, self.copy_all, self.to_plane):
            b.setEnabled(False)
            h.addWidget(b)
        v.addLayout(h)
        self.table.currentCellChanged.connect(self._row_help)

    def set_results(self, results):
        self.results = results

    def show_object(self, o):
        self.obj = o
        title, hk, rows = describe_rows(o, self.results)
        for b in (self.copy_xyz, self.copy_all, self.to_plane):
            b.setEnabled(o is not None)
        if o is None:
            self.title.setText("Click an atom, a critical point or a Laplacian critical point in the 3D view.")
            self.table.setRowCount(0)
            self.help.setText("")
            return
        self.title.setText(f"<h3 style='margin:2px 0'>{title}</h3>")
        self.title.setToolTip(helptext.html(hk) if hk else "")
        self.help.setText(helptext.html(hk) if hk else "")
        self.table.setRowCount(len(rows))
        for i, (k, v, h) in enumerate(rows):
            a, b = QTableWidgetItem(k), QTableWidgetItem(v)
            a.setData(Qt.UserRole, h)
            if h:
                tip = helptext.html(h)
                a.setToolTip(tip); b.setToolTip(tip)
                a.setText(k + "  ⓘ")
            self.table.setItem(i, 0, a)
            self.table.setItem(i, 1, b)
        self.table.resizeRowsToContents()

    def _row_help(self, row, *_):
        it = self.table.item(row, 0)
        if it is not None and it.data(Qt.UserRole):
            self.help.setText(helptext.html(it.data(Qt.UserRole)))

    def _copy(self, row):
        if self.obj is None:
            return
        _, _, rows = describe_rows(self.obj, self.results)
        if row is not None:
            txt = rows[0][1].replace(",", "")
        else:
            txt = "\n".join(f"{k}\t{v}" for k, v, _ in rows)
        QGuiApplication.clipboard().setText(txt)
