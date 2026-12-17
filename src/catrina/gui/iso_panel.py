"""Isosurfaces: compute (or open) a Gaussian cube file and draw its isosurface in the 3D view."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QVBoxLayout,
                               QWidget)

from catrina import helptext
from catrina.results import read_cube

PROP_LABELS = {
    "rho": "ρ  Electron density", "laplacian": "∇²ρ  Laplacian of the density", "neg_laplacian": "L = −∇²ρ",
    "grad_norm": "|∇ρ|  Gradient norm", "ELF": "ELF  Electron localization function",
    "G": "G  Kinetic energy density (Lagrangian)", "K": "K  Kinetic energy density (Hamiltonian)",
    "V": "V  Potential energy density", "H": "H  Total energy density",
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
DEFAULT_ISO = {"rho": 0.05, "laplacian": 0.5, "neg_laplacian": 0.5, "grad_norm": 0.1, "ELF": 0.8,
               "G": 0.1, "K": 0.1, "V": 0.2, "H": 0.05, "spin_density_axis": 0.005, "spin_density": 0.005,
               "m_x": 0.005, "m_y": 0.005, "m_z": 0.005, "LOL": 0.5, "RDG": 0.5, "sign_lambda2_rho": 0.02,
               "IRI": 1.0, "IGMH": 0.01, "ESP": 0.05}
SIGNED = {"laplacian", "neg_laplacian", "K", "V", "H", "spin_density_axis", "m_x", "m_y", "m_z", "ESP",
          "sign_lambda2_rho"}
MAX_TRIANGLES = 40000


def isosurface_meshes(cube_path, value, color="#FF8A1F", opacity=0.6, both_signs=False):
    """Marching-cubes meshes (bohr) of a cube file at +value (and -value)."""
    from skimage.measure import marching_cubes
    org, axes, vals, _atoms = read_cube(cube_path)
    out = []
    signs = (1.0, -1.0) if both_signs else (1.0,)
    for sgn in signs:
        lev = sgn * float(value)
        if not (vals.min() < lev < vals.max()):
            continue
        step = 1
        while True:
            verts, faces, _n, _v = marching_cubes(vals, level=lev, step_size=step, allow_degenerate=False)
            if len(faces) <= MAX_TRIANGLES or step >= 4:
                break
            step += 1
        V = org + verts @ np.asarray(axes, float)       # index space -> bohr (axes are the voxel vectors)
        col = color if sgn > 0 else QColor(color).darker(100).name()
        if sgn < 0:
            c = QColor(color)
            col = QColor.fromHsv((c.hue() + 180) % 360, c.saturation(), c.value()).name()
        out.append({"verts": V, "faces": faces.astype(int), "color": col, "opacity": opacity, "level": lev})
    return out


class IsoPanel(QWidget):
    status = Signal(str)

    def __init__(self, view_getter, call, parent=None):
        super().__init__(parent)
        self.view_getter = view_getter
        self.call = call
        self.results = None
        self.cube = None
        self.color = QColor("#FF8A1F")
        lv = QVBoxLayout(self)
        lv.setContentsMargins(6, 6, 6, 6)
        g1 = QGroupBox("1. Property on a 3D grid (cube file)")
        f1 = QFormLayout(g1)
        self.prop = QComboBox()
        for k, v in PROP_LABELS.items():
            self.prop.addItem(v, k)
        self.prop.currentIndexChanged.connect(self._prop_changed)
        f1.addRow("Property", self.prop)
        self.prop_help = QLabel("")
        self.prop_help.setWordWrap(True); self.prop_help.setTextFormat(Qt.RichText)
        self.prop_help.setProperty("role", "hint")
        f1.addRow(self.prop_help)
        self.spacing = QDoubleSpinBox(); self.spacing.setRange(0.05, 1.0); self.spacing.setDecimals(3)
        self.spacing.setValue(0.15); self.spacing.setSuffix(" bohr")
        self.spacing.setToolTip("Distance between grid points. 0.15 bohr gives smooth surfaces; smaller is finer "
                                "but slower.")
        f1.addRow("Grid spacing", self.spacing)
        self.padding = QDoubleSpinBox(); self.padding.setRange(1.0, 15.0); self.padding.setValue(4.0)
        self.padding.setSuffix(" bohr")
        f1.addRow("Margin around the nuclei", self.padding)
        hb = QHBoxLayout()
        self.compute_btn = QPushButton("Compute"); self.compute_btn.setProperty("role", "primary")
        self.compute_btn.clicked.connect(self.compute)
        open_btn = QPushButton("Open a cube file…"); open_btn.clicked.connect(self.open_cube)
        hb.addWidget(self.compute_btn, 1); hb.addWidget(open_btn)
        f1.addRow(hb)
        self.cube_label = QLabel("no cube loaded"); self.cube_label.setProperty("role", "hint")
        self.cube_label.setWordWrap(True)
        f1.addRow(self.cube_label)
        lv.addWidget(g1)
        g2 = QGroupBox("2. Surface")
        f2 = QFormLayout(g2)
        self.value = QDoubleSpinBox(); self.value.setDecimals(5); self.value.setRange(1e-6, 1e5)
        self.value.setValue(0.05); self.value.setSingleStep(0.01)
        self.value.editingFinished.connect(self.show_iso)
        f2.addRow("Iso value (au)", self.value)
        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(0, 1000)
        self.slider.sliderReleased.connect(lambda: self._slider(self.slider.value(), True))
        self.slider.valueChanged.connect(lambda v: self._slider(v, False))
        f2.addRow("", self.slider)
        self.both = QCheckBox("Also the negative value (−iso, other colour)")
        self.both.toggled.connect(lambda _: self.show_iso())
        f2.addRow(self.both)
        self.opacity = QSlider(Qt.Horizontal); self.opacity.setRange(15, 100); self.opacity.setValue(60)
        self.opacity.sliderReleased.connect(self.show_iso)
        f2.addRow("Opacity", self.opacity)
        cbtn = QPushButton("Colour…"); cbtn.clicked.connect(self._pick_color)
        f2.addRow("Colour", cbtn)
        hb2 = QHBoxLayout()
        show = QPushButton("Show"); show.setProperty("role", "primary"); show.clicked.connect(self.show_iso)
        hide = QPushButton("Hide"); hide.clicked.connect(lambda: self.view_getter().clear_isosurface())
        hb2.addWidget(show, 1); hb2.addWidget(hide)
        f2.addRow(hb2)
        lv.addWidget(g2)
        g3 = QGroupBox("3. The numbers of the cube")
        h3 = QHBoxLayout(g3)
        self.exp_csv = QPushButton("Export CSV (x, y, z, value)…")
        self.exp_csv.clicked.connect(lambda: self.export("csv"))
        self.exp_npz = QPushButton("Export NumPy (.npz)…")
        self.exp_npz.clicked.connect(lambda: self.export("npz"))
        for b in (self.exp_csv, self.exp_npz):
            b.setEnabled(False)
            h3.addWidget(b)
        lv.addWidget(g3)
        note = QLabel("Cube files go to the results folder (cubes/) in the Gaussian format, readable by VMD, Avogadro, "
                      "VESTA and others. Save the picture with the button under the 3D view (images/).")
        note.setWordWrap(True); note.setProperty("role", "hint")
        lv.addWidget(note)
        lv.addStretch(1)
        self._prop_changed()

    def _prop_changed(self, *a):
        p = self.prop.currentData()
        self.value.setValue(DEFAULT_ISO.get(p, 0.05))
        self.both.blockSignals(True)
        self.both.setChecked(p in SIGNED)
        self.both.blockSignals(False)
        self.prop_help.setText(helptext.html(p))

    def _slider(self, v, final):
        lo, hi = math.log10(1e-4), math.log10(100.0)
        self.value.setValue(10 ** (lo + (hi - lo) * v / 1000.0))
        if final:
            self.show_iso()

    def _pick_color(self):
        c = QColorDialog.getColor(self.color, self, "Isosurface colour")
        if c.isValid():
            self.color = c
            self.show_iso()

    def set_results(self, results):
        self.results = results
        self.cube = results.cubes[-1] if results and results.cubes else None
        self.cube_label.setText(str(self.cube.name) if self.cube else "no cube loaded")
        self._enable_export()

    def compute(self):
        if self.results is None:
            QMessageBox.information(self, "Isosurfaces", "Open a result first (File ▸ Open results).")
            return
        prop = self.prop.currentData()
        self.compute_btn.setEnabled(False)
        self.cube_label.setText(f"Computing {PROP_LABELS[prop]} on the grid…")
        payload = {"property": prop, "spacing": self.spacing.value(), "padding": self.padding.value(),
                   "name": f"{self.results.name}_{prop}_{time.strftime('%H%M%S')}"}
        self.call("/api/cube", payload, self._got, self._failed, "cube file")

    def _got(self, res):
        self.compute_btn.setEnabled(True)
        self.cube = Path(res["path"])
        self.cube_label.setText(f"{self.cube.name}: {res['shape'][0]}×{res['shape'][1]}×{res['shape'][2]} points, "
                                f"values {res['min']:.3g} … {res['max']:.3g} au ({res['eval_seconds']:.1f} s)")
        self._enable_export()
        self.show_iso()

    def _failed(self, msg):
        self.compute_btn.setEnabled(True)
        self.cube_label.setText("")
        QMessageBox.warning(self, "Cube", f"The cube could not be computed:\n{msg}")

    def open_cube(self):
        start = str(self.results.state_dir / "cubes") if self.results else ""
        fn, _ = QFileDialog.getOpenFileName(self, "Open a cube file", start, "Cube files (*.cube *.cub)")
        if fn:
            self.load_cube_file(fn)

    def load_cube_file(self, fn):
        self.cube = Path(fn)
        try:
            _o, _a, vals, _at = read_cube(self.cube)
            self.cube_label.setText(f"{self.cube.name}: {'×'.join(str(n) for n in vals.shape)} points, values "
                                    f"{vals.min():.3g} … {vals.max():.3g}")
        except Exception as exc:
            QMessageBox.warning(self, "Cube", f"{self.cube.name} could not be read:\n{exc}")
            self.cube = None
            return
        self._enable_export()
        self.show_iso()

    def _enable_export(self):
        for b in (self.exp_csv, self.exp_npz):
            b.setEnabled(self.cube is not None)

    def export(self, fmt):
        if self.cube is None:
            return
        from catrina import planeio
        ext = ".csv" if fmt == "csv" else ".npz"
        fn, _ = QFileDialog.getSaveFileName(self, "Export the cube", str(self.cube.with_suffix(ext)),
                                            "CSV (*.csv)" if fmt == "csv" else "NumPy (*.npz)")
        if not fn:
            return
        try:
            (planeio.save_cube_csv if fmt == "csv" else planeio.save_cube_npz)(self.cube, fn)
        except Exception as exc:
            QMessageBox.warning(self, "Export", f"Could not write {fn}:\n{exc}")
            return
        self.status.emit(f"Saved {fn}")

    def show_iso(self):
        if self.cube is None:
            return
        try:
            meshes = isosurface_meshes(self.cube, self.value.value(), self.color.name(),
                                       self.opacity.value() / 100.0, self.both.isChecked())
        except Exception as exc:
            QMessageBox.warning(self, "Isosurface", f"The surface could not be built:\n{exc}")
            return
        if not meshes:
            self.status.emit("No surface at this value: choose another iso value")
        self.view_getter().set_isosurface(meshes)
