"""Plot Studio window: spectra, SCF convergence and MD figures from catrina-scf results, with journal/slide
style presets and PNG/SVG/PDF export (matplotlib, embedded with the Qt Agg canvas)."""
from __future__ import annotations

import json

from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)

from catrina import plot_studio as ps


class PlotStudio(QWidget):
    KINDS = [("UV-Vis spectrum", "uvvis"), ("IR spectrum", "ir"), ("Raman spectrum", "raman"),
             ("SCF convergence", "convergence"), ("MD energies", "md")]

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        self._Canvas = FigureCanvasQTAgg
        self.setWindowTitle("CATRINA – Plot Studio")
        self.results, self.fig = None, None
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        b = QPushButton("Open results (JSON)…"); b.clicked.connect(self.open); bar.addWidget(b)
        self.kind = QComboBox(); self.kind.addItems([k for k, _ in self.KINDS]); bar.addWidget(self.kind)
        self.style = QComboBox(); self.style.addItems(list(ps.STYLES)); bar.addWidget(self.style)
        bar.addWidget(QLabel("FWHM"))
        self.fwhm = QDoubleSpinBox(); self.fwhm.setRange(0, 500); self.fwhm.setValue(0); self.fwhm.setSpecialValueText("auto")
        bar.addWidget(self.fwhm)
        self.shape = QComboBox(); self.shape.addItems(["gaussian", "lorentzian"]); bar.addWidget(self.shape)
        for w in (self.kind, self.style, self.shape):
            w.currentIndexChanged.connect(self.draw)
        self.fwhm.valueChanged.connect(self.draw)
        b = QPushButton("Export…"); b.clicked.connect(self.export); bar.addWidget(b)
        lay.addLayout(bar)
        self.area = QVBoxLayout(); lay.addLayout(self.area, 1)
        self.canvas = None

    def open(self, path=None):
        path = path or QFileDialog.getOpenFileName(self, "catrina-scf results", "", "JSON (*.json)")[0]
        if path:
            self.results = json.load(open(path))
            self.draw()

    def draw(self, *a):
        if self.results is None:
            return
        kind = self.KINDS[self.kind.currentIndex()][1]
        try:
            if kind in ("uvvis", "ir", "raman"):
                self.fig = ps.plot_spectrum(self.results, kind, self.style.currentText(), self.fwhm.value() or None,
                                            self.shape.currentText())
            elif kind == "convergence":
                self.fig = ps.plot_convergence(self.results, self.style.currentText())
            else:
                self.fig = ps.plot_md(self.results, self.style.currentText())
        except KeyError as e:
            QMessageBox.information(self, "CATRINA", f"These results contain no data for this figure ({e}).")
            return
        if self.canvas is not None:
            self.area.removeWidget(self.canvas); self.canvas.deleteLater()
        self.canvas = self._Canvas(self.fig)
        self.area.addWidget(self.canvas)

    def export(self, path=None):
        if self.fig is None:
            return None
        path = path or QFileDialog.getSaveFileName(self, "Export figure", "figure.pdf", "PDF (*.pdf);;SVG (*.svg);;PNG (*.png)")[0]
        return ps.save(self.fig, path) if path else None
