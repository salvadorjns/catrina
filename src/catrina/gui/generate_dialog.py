"""Generate an ORCA .gbw from XYZ coordinates (basis set, relativistic Hamiltonian, method)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QProcess, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from catrina import orca
from catrina.gui import theme


class GenerateDialog(QDialog):
    gbw_ready = Signal(str)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Generate an ORCA wavefunction — CATRINA")
        self.resize(1040, 680)
        self.proc = None
        root = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split, 1)

        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 6, 0)
        g0 = QGroupBox("Molecule")
        f0 = QFormLayout(g0)
        hb = QHBoxLayout()
        self.xyz_path = QLineEdit(); self.xyz_path.setPlaceholderText("an .xyz file, or paste coordinates below")
        b = QPushButton("Open .xyz…"); b.clicked.connect(self._open_xyz)
        bb = QPushButton("Draw / build…"); bb.setProperty("role", "primary")
        bb.setToolTip("Draw the molecule, type a SMILES or open a .mol/.sdf/.pdb file; CATRINA makes the 3D "
                      "coordinates (RDKit)")
        bb.clicked.connect(self._build)
        hb.addWidget(self.xyz_path, 1); hb.addWidget(b); hb.addWidget(bb)
        f0.addRow("XYZ file", hb)
        self.coords = QPlainTextEdit()
        self.coords.setPlaceholderText("Symbol  x  y  z   (angstrom), one atom per line")
        self.coords.setMinimumHeight(120)
        self.coords.textChanged.connect(self._update)
        f0.addRow("Coordinates", self.coords)
        self.name = QLineEdit(); self.name.setPlaceholderText("molecule")
        self.name.textChanged.connect(self._update)
        f0.addRow("Name", self.name)
        hb2 = QHBoxLayout()
        self.charge = QSpinBox(); self.charge.setRange(-20, 20); self.charge.valueChanged.connect(self._update)
        self.mult = QSpinBox(); self.mult.setRange(1, 15); self.mult.valueChanged.connect(self._update)
        hb2.addWidget(QLabel("Charge")); hb2.addWidget(self.charge); hb2.addSpacing(16)
        hb2.addWidget(QLabel("Multiplicity")); hb2.addWidget(self.mult); hb2.addStretch(1)
        f0.addRow(hb2)
        lv.addWidget(g0)

        g1 = QGroupBox("Calculation (one choice per category, as ORCA requires)")
        f1 = QFormLayout(g1)
        self.rel = QComboBox()
        for k, t in orca.RELATIVISTIC.items():
            self.rel.addItem(t, k)
        self.rel.currentIndexChanged.connect(self._rel_changed)
        f1.addRow("Relativistic Hamiltonian", self.rel)
        self.basis = QComboBox()
        self.basis.setEditable(True)
        self.basis.currentTextChanged.connect(self._update)
        f1.addRow("Basis set (all-electron)", self.basis)
        self.method = QComboBox()
        for k, t in orca.METHODS.items():
            self.method.addItem(t, k)
        self.method.currentIndexChanged.connect(self._update)
        f1.addRow("Method", self.method)
        hb3 = QHBoxLayout()
        self.nprocs = QSpinBox(); self.nprocs.setRange(1, 256); self.nprocs.valueChanged.connect(self._update)
        self.maxcore = QSpinBox(); self.maxcore.setRange(500, 512000); self.maxcore.setValue(2000)
        self.maxcore.setSingleStep(500); self.maxcore.setSuffix(" MB"); self.maxcore.valueChanged.connect(self._update)
        hb3.addWidget(QLabel("Processes")); hb3.addWidget(self.nprocs); hb3.addSpacing(16)
        hb3.addWidget(QLabel("Memory per process")); hb3.addWidget(self.maxcore); hb3.addStretch(1)
        f1.addRow(hb3)
        self.tight = QCheckBox("TightSCF"); self.tight.setChecked(True); self.tight.toggled.connect(self._update)
        f1.addRow(self.tight)
        self.extra = QLineEdit(); self.extra.setPlaceholderText("other keywords for the ! line (optional)")
        self.extra.textChanged.connect(self._update)
        f1.addRow("Extra keywords", self.extra)
        note = QLabel("The method chosen here only prepares the orbitals that start CATRINA's four-component "
                      "calculation. To analyse a correlated density, choose it in Run ▸ Method.")
        note.setWordWrap(True); note.setProperty("role", "hint")
        f1.addRow(note)
        lv.addWidget(g1)
        self.warn = QLabel(""); self.warn.setWordWrap(True)
        lv.addWidget(self.warn)
        lv.addStretch(1)
        split.addWidget(left)

        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(6, 0, 0, 0)
        lab = QLabel("ORCA input (editable)"); lab.setProperty("role", "subtitle")
        rv.addWidget(lab)
        self.preview = QPlainTextEdit()
        f = QFont("DejaVu Sans Mono"); f.setPointSize(9)
        self.preview.setFont(f)
        self.preview.setLineWrapMode(QPlainTextEdit.NoWrap)
        rv.addWidget(self.preview, 2)
        lab2 = QLabel("ORCA output"); lab2.setProperty("role", "subtitle")
        rv.addWidget(lab2)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True); self.out.setFont(f)
        self.out.setLineWrapMode(QPlainTextEdit.NoWrap)
        rv.addWidget(self.out, 1)
        split.addWidget(right)
        split.setSizes([520, 520])

        bh = QHBoxLayout()
        self.orca_label = QLabel(""); self.orca_label.setProperty("role", "hint")
        bh.addWidget(self.orca_label, 1)
        save = QPushButton("Save input…"); save.clicked.connect(self._save_input)
        self.native_btn = QPushButton("Calculate in CATRINA (no ORCA)"); self.native_btn.setProperty("role", "primary")
        self.native_btn.setToolTip("Save the structure as .xyz (with charge and multiplicity) and open the Run dialog: "
                                   "basis from the Basis Set Exchange library, reference orbitals and the 4c "
                                   "calculation all inside CATRINA.")
        self.native_btn.clicked.connect(self._native)
        self.run_btn = QPushButton("Run ORCA")
        self.run_btn.clicked.connect(self._run)
        close = QPushButton("Close"); close.clicked.connect(self.reject)
        bh.addWidget(save); bh.addWidget(self.native_btn); bh.addWidget(self.run_btn); bh.addWidget(close)
        root.addLayout(bh)
        self._rel_changed()
        self._orca_status()

    # ------------------------------------------------------------------
    def _orca_status(self):
        exe = orca.find_orca(self.settings.orca_dir)
        if exe:
            self.orca_label.setText(f"ORCA: {exe}")
        else:
            self.orca_label.setText("ORCA was not found: set its folder in Settings, or save the input and run it yourself.")
        self.run_btn.setEnabled(exe is not None)

    def _open_xyz(self):
        fn, _ = QFileDialog.getOpenFileName(self, "XYZ coordinates", "", "XYZ (*.xyz);;All files (*)")
        if fn:
            self.xyz_path.setText(fn)
            try:
                atoms = orca.read_xyz(fn)
            except ValueError as exc:
                QMessageBox.warning(self, "XYZ", str(exc))
                return
            self.coords.setPlainText("\n".join(f"{s:<3s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, x, y, z in atoms))
            if not self.name.text():
                self.name.setText(Path(fn).stem)

    def _build(self):
        from catrina.gui.builder import BuilderDialog
        d = BuilderDialog(self)
        if d.exec() and d.result_xyz:
            xyz, charge, mult, name = d.result_xyz
            self.coords.setPlainText(xyz)
            self.charge.setValue(int(charge))
            self.mult.setValue(int(mult))
            if name:
                self.name.setText(name)
            self.extra.setText((self.extra.text() + " Opt").strip() if "opt" not in self.extra.text().lower() else
                               self.extra.text())

    def _rel_changed(self, *a):
        rel = self.rel.currentData()
        cur = self.basis.currentText()
        self.basis.blockSignals(True)
        self.basis.clear()
        for k, (desc, hams) in orca.BASIS_SETS.items():
            if rel in hams:
                self.basis.addItem(k)
                self.basis.setItemData(self.basis.count() - 1, desc, Qt.ToolTipRole)
        if cur and self.basis.findText(cur) >= 0:
            self.basis.setCurrentText(cur)
        self.basis.blockSignals(False)
        self._update()

    def job(self):
        atoms = orca.read_xyz(self.coords.toPlainText())
        return orca.OrcaJob(name=self.name.text().strip() or "molecule", atoms=atoms, charge=self.charge.value(),
                            multiplicity=self.mult.value(), basis=self.basis.currentText().strip(),
                            relativistic=self.rel.currentData(), method=self.method.currentData(),
                            nprocs=self.nprocs.value(), maxcore_mb=self.maxcore.value(), tight=self.tight.isChecked(),
                            extra=self.extra.text())

    def _update(self, *a):
        c = theme.colors()
        try:
            j = self.job()
        except ValueError:
            self.preview.setPlainText("")
            self.warn.setText("")
            return
        msgs = orca.check_basis(j.atoms, j.basis, j.relativistic)
        ne = orca.electron_count(j.atoms, j.charge)
        if (ne + j.multiplicity) % 2 == 0:
            msgs.append(f"{ne} electrons and multiplicity {j.multiplicity} are incompatible.")
        self.warn.setText("<br>".join(f"<span style='color:{c['warn']}'>⚠ {m}</span>" for m in msgs))
        self.preview.setPlainText(j.input_text())

    def _workdir(self):
        name = self.name.text().strip() or "molecule"
        base = Path(self.xyz_path.text()).parent if self.xyz_path.text().strip() else Path.home() / "CATRINA"
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        return d, name

    def _save_input(self):
        d, name = self._workdir()
        fn, _ = QFileDialog.getSaveFileName(self, "Save ORCA input", str(d / f"{name}.inp"), "ORCA input (*.inp)")
        if fn:
            Path(fn).write_text(self.preview.toPlainText(), encoding="utf-8")

    def _native(self):
        try:
            j = self.job()
        except ValueError as exc:
            QMessageBox.warning(self, "Molecule", str(exc))
            return
        d, name = self._workdir()
        xyz = d / f"{name}.xyz"
        lines = [str(len(j.atoms)), f"{name} charge={j.charge} multiplicity={j.multiplicity}"]
        lines += [f"{a[0]:<3s} {float(a[1]):16.10f} {float(a[2]):16.10f} {float(a[3]):16.10f}" for a in j.atoms]
        xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.gbw_ready.emit(str(xyz))
        self.accept()

    def _run(self):
        exe = orca.find_orca(self.settings.orca_dir)
        if exe is None:
            self._orca_status()
            return
        try:
            self.job()
        except ValueError as exc:
            QMessageBox.warning(self, "Molecule", str(exc))
            return
        d, name = self._workdir()
        inp = d / f"{name}.inp"
        inp.write_text(self.preview.toPlainText(), encoding="utf-8")
        self.out.clear()
        self.out.appendPlainText(f"Running ORCA in {d} …")
        self._outfile = open(d / f"{name}.out", "w", encoding="utf-8", errors="replace")
        self._gbw = d / f"{name}.gbw"
        p = QProcess(self)
        p.setWorkingDirectory(str(d))
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._done)
        self.proc = p
        self.run_btn.setEnabled(False)
        p.start(str(exe), [inp.name])          # ORCA needs its full path for parallel runs

    def _read(self):
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._outfile.write(data)
        for ln in data.splitlines():
            if any(k in ln for k in ("TOTAL RUN TIME", "FINAL SINGLE POINT ENERGY", "ERROR", "SCF CONVERGED",
                                     "ORCA TERMINATED", "E(TOT)", "E(CCSD", "E(MP2)", "Iteration")):
                self.out.appendPlainText(ln.strip())

    def _done(self, code, status):
        self._outfile.close()
        self.run_btn.setEnabled(True)
        if code == 0 and self._gbw.exists():
            self.out.appendPlainText(f"\nDone: {self._gbw}")
            if QMessageBox.question(self, "ORCA finished", f"{self._gbw.name} is ready.\n\nRun CATRINA on it now?") \
                    == QMessageBox.Yes:
                self.gbw_ready.emit(str(self._gbw))
                self.accept()
        else:
            self.out.appendPlainText(f"\nORCA stopped with code {code}; see {self._gbw.with_suffix('.out')}")
