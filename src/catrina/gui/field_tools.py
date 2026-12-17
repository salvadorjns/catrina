"""Calculations on plane maps and cube files (ParaView-style Calculator and Integrate Variables):
integrals over the plane or a region, the flux of a current-density map, statistics, and new maps from
expressions of several maps on the same grid (A - B, A * B, A / B, sqrt(...), ...). Uses catrina.fieldops."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QVBoxLayout)

from catrina import fieldops


class IntegrateDialog(QDialog):
    """Integral, flux and statistics of one property of the current plane map."""

    def __init__(self, data, prop, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Integrate over the plane")
        self.data = data
        f = QFormLayout(self)
        self.prop = QComboBox()
        for k in data["grids"]:
            self.prop.addItem(k, k)
        if prop in data["grids"]:
            self.prop.setCurrentText(prop)
        f.addRow("Property", self.prop)
        self.part = QComboBox()
        for t, k in (("everything", ""), ("positive part only", "positive"), ("negative part only", "negative")):
            self.part.addItem(t, k)
        f.addRow("Part", self.part)
        self.above = QDoubleSpinBox(); self.above.setDecimals(6); self.above.setRange(0, 1e6); self.above.setValue(0)
        f.addRow("Only where |value| > (0: everywhere)", self.above)
        self.rect = QLineEdit(); self.rect.setPlaceholderText("u0,u1,v0,v1 in bohr (empty: the whole plane)")
        f.addRow("Rectangle", self.rect)
        self.disc = QLineEdit(); self.disc.setPlaceholderText("u,v,radius in bohr (empty: none)")
        f.addRow("Disc", self.disc)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True); self.out.setMinimumHeight(170)
        f.addRow(self.out)
        bb = QDialogButtonBox()
        go = bb.addButton("Integrate", QDialogButtonBox.ActionRole); go.clicked.connect(self.run)
        st = bb.addButton("Statistics", QDialogButtonBox.ActionRole); st.clicked.connect(self.stats)
        bb.addButton(QDialogButtonBox.Close).clicked.connect(self.accept)
        f.addRow(bb)

    def _region(self):
        reg = {}
        part = self.part.currentData()
        if part:
            reg[part] = True
        if self.above.value() > 0:
            reg["above"] = self.above.value()
        if self.rect.text().strip():
            reg["rect"] = [float(t) for t in self.rect.text().split(",")]
        if self.disc.text().strip():
            reg["disc"] = [float(t) for t in self.disc.text().split(",")]
        return reg

    def run(self):
        try:
            p = self.prop.currentData()
            val = fieldops.integrate_plane(self.data, p, **self._region())
            txt = f"integral of {p} over the region: {val:.10g} (bohr^2 x unit of {p})"
            if p == "J_n":
                txt += f"\n= {val * fieldops.CURRENT_AU_TO_NA_PER_T:.6g} nA/T (current through the plane, J_n)"
            self.out.setPlainText(txt)
        except Exception as exc:
            QMessageBox.warning(self, "Integrate", str(exc))

    def stats(self):
        try:
            self.out.setPlainText(json.dumps(fieldops.plane_stats(self.data, self.prop.currentData()), indent=1))
        except Exception as exc:
            QMessageBox.warning(self, "Statistics", str(exc))


class CalculatorDialog(QDialog):
    """A new map = expression of the current map (name A) and other plane files on the same grid (B, C, ...)."""

    def __init__(self, data, parent=None, start_dir=""):
        super().__init__(parent)
        self.setWindowTitle("Map calculator")
        self.maps = {"A": data}
        self.start_dir = start_dir
        v = QVBoxLayout(self)
        v.addWidget(QLabel("A is the map on screen; add other plane files (same plane and points) as B, C, …\n"
                           "Variables: the map name (its first property) or NAME_property, e.g. A_rho, B_J_u, or just\n"
                           "the property name. Operators + - * / **, functions abs sqrt exp log log10 minimum maximum where."))
        self.lst = QLabel(self._list())
        v.addWidget(self.lst)
        add = QPushButton("Add a plane file…"); add.clicked.connect(self.add); v.addWidget(add)
        h = QHBoxLayout()
        self.expr = QLineEdit(); self.expr.setPlaceholderText("e.g.  A_rho - B_rho - C_rho     or     sqrt(J_u**2 + J_v**2)")
        self.name = QLineEdit("result"); self.name.setMaximumWidth(120)
        h.addWidget(QLabel("Expression")); h.addWidget(self.expr, 1); h.addWidget(QLabel("name")); h.addWidget(self.name)
        v.addLayout(h)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.compute); bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.result = None

    def _list(self):
        return "\n".join(f"{k}: {d.get('definition', '')} ({', '.join(d['grids'])})" for k, d in self.maps.items())

    def add(self):
        from catrina import planeio
        fn, _ = QFileDialog.getOpenFileName(self, "Plane map", self.start_dir, "Plane maps (*.cplane.npz *.npz *.cube)")
        if not fn:
            return
        try:
            self.maps[chr(ord("A") + len(self.maps))] = planeio.load(fn)
        except Exception as exc:
            QMessageBox.warning(self, "Open", str(exc)); return
        self.lst.setText(self._list())

    def compute(self):
        try:
            self.result = fieldops.plane_calc(self.expr.text(), self.maps, self.name.text().strip() or "result")
        except Exception as exc:
            QMessageBox.warning(self, "Calculator", str(exc)); return
        self.accept()


class CubeToolsDialog(QDialog):
    """Integrals, statistics, arithmetic and VTK export of cube files."""

    def __init__(self, parent=None, start_dir=""):
        super().__init__(parent)
        self.setWindowTitle("Cube files: integrate, combine, export")
        self.start_dir = start_dir
        self.cubes = {}
        v = QVBoxLayout(self)
        self.lst = QLabel("(no cube files yet)")
        v.addWidget(self.lst)
        add = QPushButton("Add a cube file…"); add.clicked.connect(self.add); v.addWidget(add)
        h = QHBoxLayout()
        self.expr = QLineEdit(); self.expr.setPlaceholderText("expression of A, B, …  e.g.  A - B - C")
        h.addWidget(QLabel("Expression")); h.addWidget(self.expr, 1)
        v.addLayout(h)
        self.pos = QCheckBox("positive part only"); self.neg = QCheckBox("negative part only")
        h2 = QHBoxLayout(); h2.addWidget(self.pos); h2.addWidget(self.neg); v.addLayout(h2)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True); self.out.setMinimumHeight(160); v.addWidget(self.out)
        bb = QDialogButtonBox()
        for t, f in (("Integrate A", self.integrate), ("Statistics of A", self.stats), ("Compute expression…", self.calc),
                     ("Export A to VTK…", self.vtk)):
            b = bb.addButton(t, QDialogButtonBox.ActionRole); b.clicked.connect(f)
        bb.addButton(QDialogButtonBox.Close).clicked.connect(self.accept)
        v.addWidget(bb)

    def add(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Cube file", self.start_dir, "Cube files (*.cube *.cub)")
        if fn:
            self.cubes[chr(ord("A") + len(self.cubes))] = fn
            self.lst.setText("\n".join(f"{k}: {Path(p).name}" for k, p in self.cubes.items()))

    def _need(self):
        if "A" not in self.cubes:
            QMessageBox.information(self, "Cubes", "Add a cube file first."); return False
        return True

    def integrate(self):
        if self._need():
            val = fieldops.integrate_cube(self.cubes["A"], positive=self.pos.isChecked(), negative=self.neg.isChecked())
            self.out.setPlainText(f"integral of A over the cube: {val:.10g} (bohr^3 x unit)")

    def stats(self):
        if self._need():
            self.out.setPlainText(json.dumps(fieldops.cube_stats(self.cubes["A"]), indent=1))

    def calc(self):
        if not self._need():
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Result cube", self.start_dir, "Cube (*.cube)")
        if fn:
            try:
                fieldops.cube_calc(self.expr.text(), self.cubes, fn)
                self.out.setPlainText(f"written {fn}\n" + json.dumps(fieldops.cube_stats(fn), indent=1))
            except Exception as exc:
                QMessageBox.warning(self, "Calculator", str(exc))

    def vtk(self):
        if not self._need():
            return
        fn, _ = QFileDialog.getSaveFileName(self, "VTK file (ParaView)", self.start_dir, "VTK (*.vtk)")
        if fn:
            o, axes, V, _a, _t = fieldops.read_cube(self.cubes["A"])
            fieldops.save_cube_vtk(fn, o, axes, V)
            self.out.setPlainText(f"written {fn} (open it in ParaView)")
