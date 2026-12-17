"""VTK viewer window (open source, BSD-3): isosurfaces, volume rendering and cut planes of cube files,
molecules, normal-mode animation, PNG and GIF export. Falls back to CATRINA's own QPainter viewer
(gui.canvas3d.MoleculeView) when VTK or its Qt interactor is not available."""
from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

from catrina import viewer_vtk as vv


def _interactor(parent):
    try:
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        return QVTKRenderWindowInteractor(parent)
    except Exception:
        return None


class VTKViewerWindow(QWidget):
    def __init__(self, parent=None, offscreen=False):
        super().__init__(parent)
        self.setWindowTitle("CATRINA – VTK viewer")
        self.cube, self.symbols, self.coords, self.modes, self.freqs = None, None, None, None, None
        self.frames, self.frame_i = [], 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        b = QPushButton("Open cube…"); b.clicked.connect(self.open_cube); bar.addWidget(b)
        b = QPushButton("Open frequencies (catrina-scf JSON)…"); b.clicked.connect(self.open_freq); bar.addWidget(b)
        bar.addWidget(QLabel("Isovalue"))
        self.iso = QDoubleSpinBox(); self.iso.setDecimals(5); self.iso.setRange(1e-6, 100); self.iso.setValue(0.05)
        self.iso.setSingleStep(0.005); self.iso.valueChanged.connect(self.refresh); bar.addWidget(self.iso)
        self.both = QCheckBox("±"); self.both.toggled.connect(self.refresh); bar.addWidget(self.both)
        self.vol = QCheckBox("Volume"); self.vol.toggled.connect(self.refresh); bar.addWidget(self.vol)
        self.plane = QComboBox(); self.plane.addItems(["no plane", "xy", "xz", "yz"])
        self.plane.currentIndexChanged.connect(self.refresh); bar.addWidget(self.plane)
        self.mode = QComboBox(); bar.addWidget(self.mode)
        self.play = QPushButton("Animate mode"); self.play.setCheckable(True); self.play.toggled.connect(self.animate)
        bar.addWidget(self.play)
        b = QPushButton("PNG…"); b.clicked.connect(self.save_png); bar.addWidget(b)
        b = QPushButton("GIF…"); b.clicked.connect(self.save_gif); bar.addWidget(b)
        lay.addLayout(bar)
        self.scene = vv.Scene() if vv.available() else None
        self.vtkw = None if (offscreen or self.scene is None) else _interactor(self)
        if self.vtkw is not None:
            self.vtkw.GetRenderWindow().AddRenderer(self.scene.ren)
            lay.addWidget(self.vtkw, 1)
            self.vtkw.Initialize()
            self.fallback = None
        else:
            from catrina.gui.canvas3d import MoleculeView
            self.fallback = MoleculeView(self)
            lay.addWidget(self.fallback, 1)
            if self.scene is None:
                lay.addWidget(QLabel("VTK is not installed: CATRINA's own viewer is used (pip install vtk for "
                                     "volume rendering and the VTK isosurfaces)."))

    # ------------------------------------------------------------------ data
    def open_cube(self, path=None):
        path = path or QFileDialog.getOpenFileName(self, "Cube file", "", "Cube (*.cube *.cub)")[0]
        if not path:
            return
        self.cube = vv.read_cube(path)
        self.symbols, self.coords = self.cube["symbols"], self.cube["coords_bohr"] * vv.BOHR_A
        d = np.abs(self.cube["data"])
        self.iso.setValue(float(np.clip(0.05 * d.max(), 1e-5, 0.1)))
        self.refresh()

    def open_freq(self, path=None):
        path = path or QFileDialog.getOpenFileName(self, "catrina-scf output", "", "JSON (*.json)")[0]
        if not path:
            return
        g = json.load(open(path)).get("geometry", {})
        if "modes_cartesian" not in g:
            QMessageBox.warning(self, "CATRINA", "The file has no normal modes (run catrina-scf --frequencies).")
            return
        self.symbols, self.coords = g["symbols"], np.asarray(g["coords_angstrom"])
        self.modes, self.freqs = np.asarray(g["modes_cartesian"]), g["frequencies_cm1"]
        self.mode.clear()
        self.mode.addItems([f"{k + 1}: {f:.1f} cm⁻¹" for k, f in enumerate(self.freqs)])
        self.refresh()

    # ------------------------------------------------------------------ drawing
    def refresh(self, *a):
        if self.symbols is None:
            return
        if self.scene is None:
            self.fallback.load_geometry(self.symbols, self.coords)
            return
        sc = self.scene
        for k in list(sc.actors):
            sc.remove(k)
        sc.set_molecule(self.symbols, self.coords if not self.frames else self.frames[self.frame_i])
        if self.cube is not None:
            sc.add_isosurface(self.cube, self.iso.value(), both_signs=self.both.isChecked(), key="iso")
            if self.vol.isChecked():
                sc.add_volume(self.cube)
            n = {"xy": (0, 0, 1), "xz": (0, 1, 0), "yz": (1, 0, 0)}.get(self.plane.currentText())
            if n:
                sc.add_plane(self.cube, normal=n)
        if self.vtkw is not None:
            if not getattr(self, "_cam", False):
                sc.reset_camera(); self._cam = True
            self.vtkw.GetRenderWindow().Render()
        elif self.fallback is not None:
            self.fallback.load_geometry(self.symbols, self.coords)

    def animate(self, on):
        if not on or self.modes is None:
            self.timer.stop(); self.frames = []; self.refresh(); return
        k = max(self.mode.currentIndex(), 0)
        self.frames = vv.mode_frames(self.coords, self.modes[:, k], amplitude=0.25, nframes=24)
        self.frame_i = 0
        self.timer.start(50)

    def _next_frame(self):
        if not self.frames:
            return
        self.frame_i = (self.frame_i + 1) % len(self.frames)
        if self.scene is not None:
            self.scene.set_molecule(self.symbols, self.frames[self.frame_i])
            if self.vtkw is not None:
                self.vtkw.GetRenderWindow().Render()
        elif self.fallback is not None:
            self.fallback.load_geometry(self.symbols, self.frames[self.frame_i])

    # ------------------------------------------------------------------ export
    def save_png(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "PNG", "catrina_vtk.png", "PNG (*.png)")[0]
        if not path:
            return None
        if self.scene is not None:
            return vv.render_png(self.scene, path, (1600, 1200), camera_reset=self.vtkw is None)
        self.fallback.screenshot(path)
        return path

    def save_gif(self, path=None):
        if self.modes is None or self.scene is None:
            QMessageBox.information(self, "CATRINA", "Open a frequencies file first (VTK needed for GIF export).")
            return None
        path = path or QFileDialog.getSaveFileName(self, "GIF", "mode.gif", "GIF (*.gif)")[0]
        if not path:
            return None
        k = max(self.mode.currentIndex(), 0)
        extra = (lambda s: s.add_isosurface(self.cube, self.iso.value())) if self.cube is not None else None
        return vv.animate(self.symbols, vv.mode_frames(self.coords, self.modes[:, k]), path, extra=extra)
