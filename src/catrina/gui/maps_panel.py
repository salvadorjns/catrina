"""Plane maps: contour maps of a property or vector maps of a gradient field on a user plane.

Define a plane, choose what to draw, compute it on the analysis server and save publication
figures (PNG 300 dpi, PDF, SVG and the grid as .npz) in the images folder.  The numbers can be
exported (CATRINA plane file, CSV, gnuplot, one-layer cube), re-opened later and placed in the 3D
view of the molecule.
"""
from __future__ import annotations

import base64
import re
import time
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from catrina import helptext
from catrina.plotting import (BOHR_A, PROP_TITLES, STYLES, VECTOR_FIELDS, VECTOR_MODES, draw_plane_map,
                              draw_vector_map, project_lcps)

PROP_LABELS = {
    "laplacian": "∇²ρ  Laplacian of the density",
    "neg_laplacian": "L = −∇²ρ",
    "rho": "ρ  Electron density",
    "grad_norm": "|∇ρ|  Gradient norm",
    "ELF": "ELF  Electron localization function",
    "G": "G  Lagrangian kinetic energy density",
    "K": "K  Hamiltonian kinetic energy density",
    "V": "V  Potential energy density (virial)",
    "H": "H  Total energy density",
    "spin_density_axis": "m·M̂  Spin density along the molecular magnetization",
    "spin_density": "|m|  Spin magnetization density",
    "m_x": "mₓ  Spin magnetization (x)",
    "m_y": "m_y  Spin magnetization (y)",
    "m_z": "m_z  Spin magnetization (z)",
    "LOL": "LOL  Localized-orbital locator",
    "RDG": "s  Reduced density gradient (NCI)",
    "sign_lambda2_rho": "sign(λ₂)ρ  (NCI)",
    "IRI": "IRI  Interaction region indicator",
    "IGMH": "δg  IGMH interaction descriptor",
    "ESP": "V  Molecular electrostatic potential",
}
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_xyz(text: str):
    nums = re.findall(_NUM, text or "")
    if len(nums) < 3:
        return None
    return [float(x) for x in nums[:3]]


class PointField(QWidget):
    """One x, y, z entry with a Paste button."""

    def __init__(self, placeholder: str, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        b = QPushButton("Paste")
        b.setToolTip("Paste coordinates copied in the 3D viewer (right click on an atom or critical point)")
        b.clicked.connect(lambda: self.edit.setText(QGuiApplication.clipboard().text().strip()))
        h.addWidget(self.edit, 1)
        h.addWidget(b)

    def text(self):
        return self.edit.text().strip()

    def setText(self, t):
        self.edit.setText(t)


class MapsPanel(QWidget):
    status = Signal(str)
    show_plane = Signal(object, object, str, str)     # plane data, RGBA picture, name, property

    def __init__(self, parent=None):
        super().__init__(parent)
        self.call = None               # MainWindow.call(route, payload, done, fail, what)
        self.full = None               # the map of the whole window (data of the first evaluation)
        self.fixed_norm = None         # colour scale of the whole map, kept when zooming
        self._view = None              # current axis limits (plot units) after a zoom/pan
        self.lcp_atoms = None
        self.results = None
        self.data = None
        self.data_key = None
        split = QSplitter(Qt.Horizontal, self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        tr = QHBoxLayout()
        tl = QLabel("Map type"); tl.setProperty("role", "subtitle")
        self.map_type = QComboBox()
        self.map_type.addItems(["Contour map (a property)", "Vector map (a gradient field)"])
        self.map_type.currentIndexChanged.connect(self._type_changed)
        tr.addWidget(tl); tr.addWidget(self.map_type, 1)
        lv.addLayout(tr)
        g1 = QGroupBox("Plane")
        f1 = QFormLayout(g1)
        self.mode = QComboBox()
        self.mode.addItems(["Three points in the plane", "A point and two vectors in the plane",
                            "Atoms or critical points (labels)"])
        self.mode.currentIndexChanged.connect(self._mode_changed)
        f1.addRow("Defined by", self.mode)
        self.units = QComboBox()
        self.units.addItems(["Å", "bohr"])
        self.units_label = QLabel("Coordinates in")
        f1.addRow(self.units_label, self.units)
        self.p1 = PointField("x, y, z")
        self.p2 = PointField("x, y, z")
        self.p3 = PointField("x, y, z")
        self.l1, self.l2, self.l3 = QLabel("Point 1 (centre)"), QLabel("Point 2"), QLabel("Point 3")
        f1.addRow(self.l1, self.p1); f1.addRow(self.l2, self.p2); f1.addRow(self.l3, self.p3)
        self.atoms_edit = QLineEdit()
        self.atoms_edit.setPlaceholderText("e.g. O1, H2, H3   or   C1, C2 (bond axis)")
        self.atoms_label = QLabel("Labels")
        f1.addRow(self.atoms_label, self.atoms_edit)
        hint = QLabel("Right click an atom or critical point in the 3D viewer to copy its coordinates "
                      "or to send it here as point 1, 2 or 3.")
        hint.setWordWrap(True)
        hint.setProperty("role", "hint")
        f1.addRow(hint)
        lv.addWidget(g1)

        g2 = QGroupBox("What to draw")
        f2 = QFormLayout(g2)
        self.f2 = f2
        self.vfield = QComboBox()
        for k, v in VECTOR_FIELDS.items():
            self.vfield.addItem(v, k)
        self.vfield.currentIndexChanged.connect(self._vfield_changed)
        f2.addRow("Vector field", self.vfield)
        self.vhelp = QLabel("")
        self.vhelp.setWordWrap(True)
        self.vhelp.setTextFormat(Qt.RichText)
        self.vhelp.setProperty("role", "hint")
        f2.addRow(self.vhelp)
        self.vmode = QComboBox()
        for k, v in VECTOR_MODES.items():
            self.vmode.addItem(v, k)
        self.vmode.currentIndexChanged.connect(self._redraw)
        f2.addRow("Drawing", self.vmode)
        self.seeds = QSpinBox()
        self.seeds.setRange(8, 180); self.seeds.setValue(48); self.seeds.setSingleStep(8)
        self.seeds.setToolTip("Number of gradient paths that leave each nucleus in the plane")
        self.seeds.valueChanged.connect(self._redraw)
        f2.addRow("Paths per nucleus", self.seeds)
        self.vback = QComboBox()
        self.vback.addItem("Faint contours of ρ", "rho")
        self.vback.addItem("Faint contours of L = −∇²ρ", "L")
        self.vback.addItem("None", "none")
        self.vback.currentIndexChanged.connect(self._redraw)
        f2.addRow("Background", self.vback)
        vrow = QWidget(); vh = QHBoxLayout(vrow); vh.setContentsMargins(0, 0, 0, 0)
        self.c_ias = QCheckBox("Interatomic surfaces"); self.c_ias.setChecked(True)
        self.c_ias.setToolTip("Traces of the interatomic surfaces: the gradient paths that end at each BCP in the plane")
        self.c_bycol = QCheckBox("Colour paths by atom"); self.c_bycol.setChecked(True)
        for c in (self.c_ias, self.c_bycol):
            c.toggled.connect(self._redraw); vh.addWidget(c)
        f2.addRow("Options", vrow)
        self.vrows = [self.vfield, self.vhelp, self.vmode, self.seeds, self.vback, vrow]
        self.prop = QComboBox()
        for k, v in PROP_LABELS.items():
            self.prop.addItem(v, k)
        self.prop.currentIndexChanged.connect(self._prop_changed)
        f2.addRow("Property", self.prop)
        self.prop_help = QLabel("")
        self.prop_help.setWordWrap(True)
        self.prop_help.setTextFormat(Qt.RichText)
        self.prop_help.setProperty("role", "hint")
        f2.addRow(self.prop_help)
        self.style = QComboBox()
        for k, v in STYLES.items():
            self.style.addItem(v, k)
        self.style.currentIndexChanged.connect(self._redraw)
        f2.addRow("Style", self.style)
        self.unit_mode = QComboBox()
        self.unit_mode.addItems(["Å-based units (e Å⁻⁵ …)", "Atomic units"])
        self.unit_mode.currentIndexChanged.connect(self._scale_changed)
        f2.addRow("Units", self.unit_mode)
        self.vlim = QDoubleSpinBox()
        self.vlim.setRange(0.0, 1e6); self.vlim.setDecimals(3); self.vlim.setValue(0.0)
        self.vlim.setSpecialValueText("automatic")
        self.vlim.setToolTip("Colour saturation (|value|); 0 = automatic (±5 e Å⁻⁵ for the Laplacian)")
        self.vlim.valueChanged.connect(self._scale_changed)
        f2.addRow("Colour limit", self.vlim)
        row = QWidget(); rh = QHBoxLayout(row); rh.setContentsMargins(0, 0, 0, 0)
        self.c_atoms = QCheckBox("Atoms"); self.c_atoms.setChecked(True)
        self.c_cps = QCheckBox("Critical points"); self.c_cps.setChecked(True)
        self.c_paths = QCheckBox("Bond paths"); self.c_paths.setChecked(True)
        self.c_lcps = QCheckBox("Laplacian CPs"); self.c_lcps.setChecked(True)
        self.c_lcps.setToolTip("Atomic Laplacian critical points found so far (3D viewer ▸ Laplacian CPs) "
                               "that lie on the plane")
        for c in (self.c_atoms, self.c_cps, self.c_paths, self.c_lcps):
            c.toggled.connect(self._redraw); rh.addWidget(c)
        f2.addRow("Show", row)
        row2 = QWidget(); rh2 = QHBoxLayout(row2); rh2.setContentsMargins(0, 0, 0, 0)
        self.c_alabels = QCheckBox("Atom labels"); self.c_alabels.setChecked(True)
        self.c_clabels = QCheckBox("CP values"); self.c_clabels.setChecked(False)
        self.c_title = QCheckBox("Title"); self.c_title.setChecked(True)
        for c in (self.c_alabels, self.c_clabels, self.c_title):
            c.toggled.connect(self._redraw); rh2.addWidget(c)
        f2.addRow("Labels", row2)
        self.crows = [self.prop, self.prop_help, self.style, self.unit_mode, self.vlim]
        self.c_clabels_row = row2
        lv.addWidget(g2)

        g3 = QGroupBox("Grid")
        f3 = QFormLayout(g3)
        self.extent = QDoubleSpinBox()
        self.extent.setRange(0.0, 50.0); self.extent.setDecimals(2); self.extent.setValue(0.0)
        self.extent.setSpecialValueText("automatic"); self.extent.setSuffix(" Å")
        self.extent.setToolTip("Half-width of the square window; automatic fits the nuclei near the plane + 2 Å")
        f3.addRow("Half-width", self.extent)
        self.grid = QSpinBox()
        self.grid.setRange(40, 1000); self.grid.setValue(300); self.grid.setSingleStep(20)
        f3.addRow("Points per side", self.grid)
        lv.addWidget(g3)

        hb = QHBoxLayout()
        self.compute_btn = QPushButton("Compute map")
        self.compute_btn.setProperty("role", "primary")
        self.compute_btn.clicked.connect(self.compute)
        self.save_btn = QPushButton("Save figure")
        self.save_btn.setToolTip("PNG (300 dpi), PDF and SVG of the figure, in the images folder of the result")
        self.save_btn.clicked.connect(self.save)
        self.save_btn.setEnabled(False)
        hb.addWidget(self.compute_btn, 1); hb.addWidget(self.save_btn)
        lv.addLayout(hb)
        hb2 = QHBoxLayout()
        self.export_btn = QPushButton("Export data ▾")
        self.export_btn.setToolTip("The numbers of the map: a CATRINA plane file (re-openable, also in the 3D "
                                   "viewer), a CSV table of every point, a gnuplot file or a one-layer cube file")
        em = QMenu(self.export_btn)
        em.addAction("CATRINA plane file (.cplane.npz, all properties, re-openable)…", lambda: self.export("npz"))
        em.addAction("CSV: every point, its x, y, z and all properties…", lambda: self.export("csv"))
        em.addAction("gnuplot / pm3d (.dat) of the shown property…", lambda: self.export("dat"))
        em.addAction("Gaussian cube, one layer in the plane (.cube)…", lambda: self.export("cube"))
        em.addAction("VTK for ParaView/VisIt (.vtk: every property; vectors for current maps)…",
                     lambda: self.export("vtk"))
        self.export_btn.setMenu(em)
        self.export_btn.setEnabled(False)
        self.to3d_btn = QPushButton("Show in the 3D viewer")
        self.to3d_btn.setToolTip("Place this map, as drawn, in its plane in the 3D view of the molecule "
                                 "(click on it there for the values at any point)")
        self.to3d_btn.clicked.connect(self.send_to_3d)
        self.to3d_btn.setEnabled(False)
        self.open_btn = QPushButton("Open…")
        self.open_btn.setToolTip("Open a saved plane map (.cplane.npz) or a one-layer cube file")
        self.open_btn.clicked.connect(self.open_plane)
        self.calc_btn = QPushButton("Calculate ▾")
        self.calc_btn.setToolTip("Integrals, fluxes and statistics of the map, new maps from expressions of several "
                                 "maps (A − B, A·B, A/B, …), and the same for cube files")
        cm = QMenu(self.calc_btn)
        cm.addAction("Integrate / flux / statistics of this map…", self.integrate_dialog)
        cm.addAction("Map calculator (expressions of maps)…", self.calculator_dialog)
        cm.addAction("Cube files: integrate, combine, export to VTK…", self.cube_dialog)
        self.calc_btn.setMenu(cm)
        hb2.addWidget(self.export_btn); hb2.addWidget(self.calc_btn); hb2.addWidget(self.to3d_btn, 1)
        hb2.addWidget(self.open_btn)
        lv.addLayout(hb2)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setProperty("role", "hint")
        lv.addWidget(self.info)
        lv.addStretch(1)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, right)
        rv.addWidget(self.toolbar)
        zh = QHBoxLayout()
        zl = QLabel("<b>Mouse wheel</b>: zoom in/out at the cursor · <b>drag</b>: move · <b>double click</b>: "
                    "whole map. After a zoom the visible part is computed again, so it stays sharp; the colour "
                    "scale does not change.")
        zl.setWordWrap(True); zl.setProperty("role", "hint")
        self.sharp = QCheckBox("Re-compute when zoomed")
        self.sharp.setChecked(True)
        self.sharp.setToolTip("Evaluate the visible window again at full resolution after each zoom or move")
        zh.addWidget(zl, 1); zh.addWidget(self.sharp)
        rv.addLayout(zh)
        rv.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self._pan0 = None
        self._sharpen_timer = QTimer(self)
        self._sharpen_timer.setSingleShot(True)
        self._sharpen_timer.timeout.connect(self._sharpen)
        split.addWidget(right)
        split.setSizes([380, 900])
        self.lcps: dict = {}
        self._mode_changed(0)
        self._type_changed(0)
        self._prop_changed()
        self._placeholder()

    # ------------------------------------------------------------------
    def _placeholder(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.55, "Define a plane and press Compute map", ha="center", va="center", fontsize=13, color="#777")
        ax.text(0.5, 0.45, "Zoom with the mouse wheel before saving; the figure is saved as you see it.", ha="center",
                va="center", fontsize=9, color="#999")
        self.canvas.draw_idle()

    def is_vector(self) -> bool:
        return self.map_type.currentIndex() == 1

    def set_map_type(self, vector: bool):
        self.map_type.setCurrentIndex(1 if vector else 0)

    def _type_changed(self, i):
        vec = i == 1
        for w in self.vrows:
            self.f2.setRowVisible(w, vec)
        for w in self.crows:
            self.f2.setRowVisible(w, not vec)
        self.c_clabels.setVisible(not vec)
        self.compute_btn.setText("Compute vector map" if vec else "Compute map")
        self._vfield_changed()

    def _scale_changed(self, *a):
        self.fixed_norm = None
        self._redraw()

    def _prop_changed(self, *a):
        self.prop_help.setText(helptext.html(self.prop.currentData()))
        self.fixed_norm = None
        self._redraw()

    def _vfield_changed(self, *a):
        rho = self.vfield.currentData() == "rho"
        self.vhelp.setText(helptext.html("gradient_paths_map" if rho else "gradL_map"))
        self.f2.setRowVisible(self.seeds, self.is_vector() and rho)
        self.c_ias.setEnabled(rho)
        self.c_bycol.setEnabled(rho)
        self._redraw()

    def set_lcps(self, atoms: dict):
        self.lcps = dict(atoms or {})
        self._redraw()

    def set_lcp_atoms(self, atoms):
        self.lcp_atoms = set(atoms) if atoms is not None else None
        self._redraw()

    def _needed(self):
        """Grids the current drawing needs from the server."""
        if self.is_vector():
            need = {"rho"}
            need |= {"grad_u", "grad_v"} if self.vfield.currentData() == "rho" else {"neg_laplacian"}
            if self.vback.currentData() == "L":
                need.add("neg_laplacian")
            return need
        return {self.prop.currentData(), "rho"}

    def _mode_changed(self, i):
        pts = i in (0, 1)
        for w in (self.p1, self.p2, self.p3, self.l1, self.l2, self.l3, self.units, self.units_label):
            w.setVisible(pts)
        self.atoms_edit.setVisible(i == 2)
        self.atoms_label.setVisible(i == 2)
        if i == 0:
            self.l1.setText("Point 1"); self.l2.setText("Point 2"); self.l3.setText("Point 3")
        elif i == 1:
            self.l1.setText("Origin"); self.l2.setText("Vector 1"); self.l3.setText("Vector 2")

    def set_results(self, results, server=None):
        self.results = results
        self.full = None
        self.fixed_norm = None
        self._view = None
        self.data = None
        self.data_key = None
        self.save_btn.setEnabled(False)
        self._placeholder()

    def set_point(self, k: int, xyz_angstrom):
        self.units.setCurrentIndex(0)
        if self.mode.currentIndex() == 2:
            self.mode.setCurrentIndex(0)
        t = f"{xyz_angstrom[0]:.6f}, {xyz_angstrom[1]:.6f}, {xyz_angstrom[2]:.6f}"
        (self.p1, self.p2, self.p3)[k - 1].setText(t)

    def spec(self) -> str:
        i = self.mode.currentIndex()
        if i == 2:
            labs = [t for t in re.split(r"[,\s;]+", self.atoms_edit.text().strip()) if t]
            if len(labs) not in (2, 3):
                raise ValueError("Give two labels (a bond axis) or three labels.")
            return "atoms:" + ",".join(labs)
        pts = [parse_xyz(p.text()) for p in (self.p1, self.p2, self.p3)]
        if any(p is None for p in pts):
            raise ValueError("Each point or vector needs three numbers (x, y, z).")
        unit = "@bohr" if self.units.currentIndex() == 1 else ""
        body = ";".join(",".join(f"{c:.8f}" for c in p) for p in pts)
        return ("points:" if i == 0 else "vectors:") + body + unit

    def compute(self):
        if self.results is None:
            QMessageBox.information(self, "Plane maps", "Open a result first (File ▸ Open results).")
            return
        try:
            spec = self.spec()
        except ValueError as exc:
            QMessageBox.warning(self, "Plane", str(exc))
            return
        need = self._needed()
        props = sorted({"grad_vec" if k in ("grad_u", "grad_v") else k for k in need})
        ext = self.extent.value()
        payload = {"spec": spec, "properties": props, "grid": int(self.grid.value()),
                   "extent": "auto" if ext <= 0 else ext}
        self.compute_btn.setEnabled(False)
        what = VECTOR_FIELDS.get(self.vfield.currentData()) if self.is_vector() else \
            PROP_TITLES.get(self.prop.currentData(), self.prop.currentData())
        self.info.setText(f"Computing {what} on {self.grid.value()}² points…")
        self._t0 = time.time()
        self.call("/api/plane", payload, lambda res: self._got(res, spec, props), self._failed, "plane map")

    def _got(self, res, spec, props):
        self.compute_btn.setEnabled(True)
        self.data = res
        self.full = res
        self.fixed_norm = None
        self._view = None
        self.data_key = (spec, tuple(props))
        for b in (self.save_btn, self.export_btn, self.to3d_btn):
            b.setEnabled(True)
        self.info.setText(f"{res.get('definition', '')}: {res.get('points', 0)} points in "
                          f"{res.get('eval_seconds', 0):.1f} s")
        self._redraw()

    def _failed(self, msg):
        self.compute_btn.setEnabled(True)
        self.info.setText("")
        QMessageBox.warning(self, "Plane map", f"The map could not be computed:\n{msg}")

    def _redraw(self, *a):
        if self.data is None or not hasattr(self, "c_lcps"):
            return
        missing = self._needed() - set(self.data.get("grids", {}))
        if missing:
            self.info.setText("Press " + self.compute_btn.text() + " to evaluate this on the plane.")
            return
        shown = {k: v for k, v in self.lcps.items() if self.lcp_atoms is None or k in self.lcp_atoms}
        lcps = project_lcps(shown, self.data) if self.c_lcps.isChecked() and shown else None
        try:
            if self.is_vector():
                draw_vector_map(self.fig, self.data, self.vfield.currentData(), self.vmode.currentData(),
                                seeds=self.seeds.value(), ias=self.c_ias.isChecked(),
                                background=self.vback.currentData(), color_by_atom=self.c_bycol.isChecked(),
                                show_atoms=self.c_atoms.isChecked(), label_atoms=self.c_alabels.isChecked(),
                                show_cps=self.c_cps.isChecked(), show_paths=self.c_paths.isChecked(),
                                title=None if self.c_title.isChecked() else "", lcps=lcps)
            else:
                draw_plane_map(self.fig, self.data, self.prop.currentData(), style=self.style.currentData(),
                               angstrom=self.unit_mode.currentIndex() == 0,
                               vlim=self.vlim.value() or None, show_atoms=self.c_atoms.isChecked(),
                               label_atoms=self.c_alabels.isChecked(), show_cps=self.c_cps.isChecked(),
                               label_cps=self.c_clabels.isChecked(), show_paths=self.c_paths.isChecked(),
                               title=None if self.c_title.isChecked() else "", lcps=lcps,
                               fixed_norm=self.fixed_norm)
                if self.fixed_norm is None and self.data is self.full:
                    self.fixed_norm = getattr(self.fig, "catrina_norm", None)
            if self._view is not None and self.fig.axes:
                ax = self.fig.axes[0]
                ax.set_xlim(*self._view[:2]); ax.set_ylim(*self._view[2:])
        except Exception as exc:
            self.info.setText(f"Drawing failed: {exc}")
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ zoom and pan
    def _axes(self):
        return self.fig.axes[0] if self.fig.axes and self.data is not None else None

    def _on_scroll(self, ev):
        ax = self._axes()
        if ax is None or ev.inaxes is not ax or ev.xdata is None:
            return
        f = 0.8 if ev.button == "up" else 1.25
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        cx, cy = ev.xdata, ev.ydata
        self._set_view((cx - (cx - x0) * f, cx + (x1 - cx) * f, cy - (cy - y0) * f, cy + (y1 - cy) * f))

    def _on_press(self, ev):
        ax = self._axes()
        if ax is None or ev.inaxes is not ax or self.toolbar.mode:
            return
        if ev.dblclick:
            self._view = None
            if self.full is not None and self.data is not self.full:
                self.data = self.full
            self._redraw()
            return
        if ev.button == 1:
            self._pan0 = (ev.x, ev.y, ax.get_xlim(), ax.get_ylim())

    def _on_motion(self, ev):
        ax = self._axes()
        if self._pan0 is None or ax is None:
            return
        x, y, (x0, x1), (y0, y1) = self._pan0
        bb = ax.get_window_extent()
        dx = (ev.x - x) / bb.width * (x1 - x0)
        dy = (ev.y - y) / bb.height * (y1 - y0)
        ax.set_xlim(x0 - dx, x1 - dx); ax.set_ylim(y0 - dy, y1 - dy)
        self._view = (x0 - dx, x1 - dx, y0 - dy, y1 - dy)
        self.canvas.draw_idle()

    def _on_release(self, ev):
        if self._pan0 is not None:
            self._pan0 = None
            if self._view is not None:
                self._sharpen_timer.start(450)

    def _set_view(self, lim):
        ax = self._axes()
        if ax is None:
            return
        self._view = tuple(float(t) for t in lim)
        ax.set_xlim(*self._view[:2]); ax.set_ylim(*self._view[2:])
        self.canvas.draw_idle()
        self._sharpen_timer.start(450)

    def _sharpen(self):
        """Evaluate the visible window again at full resolution (same plane, same colour scale)."""
        if not self.sharp.isChecked() or self._view is None or self.full is None or self.call is None:
            return
        s = BOHR_A                                  # the maps are drawn in angstrom
        x0, x1, y0, y1 = (t / s for t in self._view)
        payload = {"spec": self.full.get("spec") or self.data_key[0], "properties": list(self.data_key[1]),
                   "grid": int(self.grid.value()), "window": [x0, x1, y0, y1]}
        view = self._view
        self.info.setText("Computing the zoomed region at full resolution…")

        def done(res):
            if self._view != view:              # the user moved on meanwhile
                return
            self.data = res
            self._redraw()
            self.info.setText(f"Zoomed region re-computed: {res.get('points', 0)} points in "
                              f"{res.get('eval_seconds', 0):.1f} s (colour scale of the whole map kept)")

        self.call("/api/plane", payload, done, lambda m: self.info.setText(f"Zoom re-computation failed: {m}"),
                  "zoomed map")

    def save(self):
        if self.data is None or self.results is None:
            return
        what = (f"grad{self.vfield.currentData()}_{self.vmode.currentData()}" if self.is_vector()
                else self.prop.currentData())
        d = self.results.images_dir
        d.mkdir(parents=True, exist_ok=True)
        base = d / f"{self.results.name}_{what}_map_{time.strftime('%Y%m%d_%H%M%S')}"
        for ext in ("png", "pdf", "svg"):
            self.fig.savefig(f"{base}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
        np.savez_compressed(f"{base}.npz", **{k: np.frombuffer(base64.b64decode(g['b64']), np.float32)
                                               .reshape(g['shape']) for k, g in self.data["grids"].items()},
                            x_bohr=np.asarray(self.data["x_bohr"]), y_bohr=np.asarray(self.data["y_bohr"]),
                            origin_bohr=np.asarray(self.data["origin_bohr"]), u=np.asarray(self.data["u"]),
                            v=np.asarray(self.data["v"]))
        self.status.emit(f"Saved {base.name}.png/.pdf/.svg in {d}")
        self.info.setText(f"Saved in {d}: {base.name}.png (300 dpi), .pdf, .svg and the grid (.npz)")

    # ------------------------------------------------------------------ export, 3D, open
    def _what(self) -> str:
        return (f"grad{self.vfield.currentData()}_{self.vmode.currentData()}" if self.is_vector()
                else self.prop.currentData())

    def export(self, fmt):
        if self.data is None:
            return
        from catrina import planeio
        d = self.results.state_dir.parent / "planes" if self.results is not None else Path.home()
        d.mkdir(parents=True, exist_ok=True)
        name = self.results.name if self.results is not None else "plane"
        prop = self.prop.currentData() if not self.is_vector() else ("rho" if "rho" in self.data["grids"] else
                                                                    next(iter(self.data["grids"])))
        ext = {"npz": ".cplane.npz", "csv": ".csv", "dat": ".dat", "cube": ".cube", "vtk": ".vtk"}[fmt]
        stem = f"{name}_{'plane' if fmt in ('npz', 'csv') else prop}_{time.strftime('%Y%m%d_%H%M%S')}"
        filt = {"npz": "CATRINA plane (*.cplane.npz)", "csv": "CSV (*.csv)", "dat": "gnuplot data (*.dat)",
                "cube": "Gaussian cube (*.cube)", "vtk": "VTK (*.vtk)"}[fmt]
        fn, _ = QFileDialog.getSaveFileName(self, "Export the plane map", str(d / (stem + ext)), filt)
        if not fn:
            return
        try:
            atoms = [(n.get("element", "X"), n["position_bohr"]) for n in (self.results.nodes if self.results else [])
                     if n.get("element") != "NNA"]
            if fmt == "npz":
                planeio.save_npz(self.data, fn, molecule=name, atoms=atoms)
            elif fmt == "csv":
                planeio.save_csv(self.data, fn)
            elif fmt == "dat":
                planeio.save_dat(self.data, fn, prop, angstrom=True)
            elif fmt == "vtk":
                from catrina import fieldops
                g = self.data["grids"]
                fieldops.save_plane_vtk(self.data, fn, vectors=("J_u", "J_v", "J_n") if all(
                    k in g for k in ("J_u", "J_v", "J_n")) else None, atoms=atoms or None)
            else:
                planeio.save_cube(self.data, fn, prop, atoms, title=name)
        except Exception as exc:
            QMessageBox.warning(self, "Export", f"Could not write {fn}:\n{exc}")
            return
        self.info.setText(f"Saved {fn}")
        self.status.emit(f"Saved {Path(fn).name}")

    def send_to_3d(self):
        if self.data is None:
            return
        from catrina import planeio
        shown = {k: v for k, v in self.lcps.items() if self.lcp_atoms is None or k in self.lcp_atoms}
        lcps = project_lcps(shown, self.data) if self.c_lcps.isChecked() and shown else None
        try:
            if self.is_vector():
                rgba = planeio.texture(self.data, vector=self.vfield.currentData(), vector_mode=self.vmode.currentData(),
                                       seeds=self.seeds.value(), ias=self.c_ias.isChecked(),
                                       background=self.vback.currentData(), color_by_atom=self.c_bycol.isChecked(),
                                       lcps=lcps)
                prop = "rho" if "rho" in self.data["grids"] else next(iter(self.data["grids"]))
            else:
                prop = self.prop.currentData()
                rgba = planeio.texture(self.data, prop, style=self.style.currentData(),
                                       angstrom=self.unit_mode.currentIndex() == 0, vlim=self.vlim.value() or None,
                                       fixed_norm=self.fixed_norm, lcps=lcps)
        except Exception as exc:
            QMessageBox.warning(self, "3D viewer", f"The map could not be drawn for the 3D view:\n{exc}")
            return
        title = (VECTOR_FIELDS.get(self.vfield.currentData()) if self.is_vector()
                 else PROP_TITLES.get(prop, prop))
        self.show_plane.emit(self.data, rgba, f"{title} — {self.data.get('definition', '')}", prop)

    def _start_dir(self):
        return str(self.results.state_dir.parent / "planes") if self.results is not None else ""

    def integrate_dialog(self):
        if self.data is None:
            QMessageBox.information(self, "Integrate", "Compute or open a map first."); return
        from catrina.gui.field_tools import IntegrateDialog
        IntegrateDialog(self.data, self.prop.currentData(), self).exec()

    def calculator_dialog(self):
        if self.data is None:
            QMessageBox.information(self, "Calculator", "Compute or open a map first."); return
        from catrina.gui.field_tools import CalculatorDialog
        d = CalculatorDialog(self.data, self, self._start_dir())
        if d.exec() and d.result is not None:
            self.load_plane_data(d.result)

    def cube_dialog(self):
        from catrina.gui.field_tools import CubeToolsDialog
        CubeToolsDialog(self, self._start_dir()).exec()

    def open_plane(self):
        from catrina import planeio
        start = str(self.results.state_dir.parent / "planes") if self.results is not None else ""
        fn, _ = QFileDialog.getOpenFileName(self, "Open a plane map", start,
                                            "Plane maps (*.cplane.npz *.npz *.cube *.cub);;All files (*)")
        if not fn:
            return
        try:
            data = planeio.load(fn)
        except Exception as exc:
            QMessageBox.warning(self, "Open", f"{Path(fn).name} could not be read:\n{exc}")
            return
        self.load_plane_data(data)

    def load_plane_data(self, data):
        """Show a re-opened plane map here (the analysis engine is not needed)."""
        self.data = self.full = data
        self.fixed_norm = None
        self._view = None
        self.data_key = (data.get("spec", ""), tuple(data.get("grids", {})))
        g = data.get("grids", {})
        known = {self.prop.itemData(i) for i in range(self.prop.count())}
        for k in g:                                   # properties of other programs or of current maps
            if k not in known:
                self.prop.addItem(k, k)
        if not self.is_vector():
            if self.prop.currentData() not in g:
                for i in range(self.prop.count()):
                    if self.prop.itemData(i) in g:
                        self.prop.setCurrentIndex(i)
                        break
        for b in (self.save_btn, self.export_btn, self.to3d_btn):
            b.setEnabled(True)
        self.info.setText(f"Opened {Path(data.get('source_file', '')).name}: {data.get('definition', '')} "
                          f"({', '.join(g)})")
        self._redraw()
