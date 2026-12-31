"""Run dialog: which .gbw files, which atoms, which method, how fine and which properties."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox,
                               QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from catrina.jobs import (CORRELATED_METHODS, CORRELATION_REFERENCES, HAMILTONIANS, QUALITY_PRESETS, SHARING_MODES,
                          TWO_COMPONENT_HAMILTONIANS, RunOptions)

CUBE_CHOICES = [("rho", "ρ"), ("laplacian", "∇²ρ"), ("ELF", "ELF"), ("LOL", "LOL"), ("G", "G"), ("grad_norm", "|∇ρ|"),
                ("RDG", "RDG (NCI)"), ("sign_lambda2_rho", "sign(λ₂)ρ"), ("IRI", "IRI"), ("IGMH", "IGMH δg"),
                ("ESP", "Electrostatic potential")]


def _hint(text):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "hint")
    return lab


class RunDialog(QDialog):
    def __init__(self, parent=None, files=None, options: RunOptions | None = None):
        super().__init__(parent)
        self.setWindowTitle("Run QTAIM — CATRINA")
        self.resize(760, 560)
        o = options or RunOptions()
        v = QVBoxLayout(self)
        tabs = QTabWidget()
        v.addWidget(tabs, 1)

        # --- Wavefunctions -------------------------------------------------------------
        w = QWidget(); wl = QVBoxLayout(w)
        wl.addWidget(_hint("Choose one or more inputs (they can be in different folders): a structure (.xyz, .mol, "
                           ".sdf, .pdb, SMILES) for a calculation from scratch entirely inside CATRINA, or a calculation "
                           "made with another program: ORCA .gbw/.molden/.out, Gaussian .fchk/.chk/.log, GAMESS "
                           ".log/.dat, Molden files (Psi4, Molpro, NWChem, Turbomole, ...), AIM .wfx/.wfn. Each is "
                           "calculated separately, one after another; the results go next to each file."))
        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        wl.addWidget(self.files, 1)
        hb = QHBoxLayout()
        add = QPushButton("Add files…"); add.setProperty("role", "primary"); add.clicked.connect(self._add)
        rem = QPushButton("Remove selected"); rem.clicked.connect(self._remove)
        hb.addWidget(add); hb.addWidget(rem); hb.addStretch(1)
        wl.addLayout(hb)
        nf = QFormLayout()
        self.basis = QLineEdit(o.basis)
        self.basis.setPlaceholderText("dyall-v2z   or   cc-pVDZ; Og=dyall-v2z")
        self.basis.setToolTip("Basis set for structure files, from the Basis Set Exchange library installed with "
                              "CATRINA (all-electron only). One name for all elements, or a default plus per-element "
                              "choices separated by ';'. Append ':uncontracted' to remove the contraction. "
                              "Dyall bases cover H to Og (Z = 1-118).")
        self.charge = QLineEdit(o.charge); self.charge.setPlaceholderText("from the file, else 0")
        self.mult = QLineEdit(o.multiplicity); self.mult.setPlaceholderText("lowest possible (1 or 2)")
        self.mult.setToolTip("Spin multiplicity 2S+1 of the reference; open shells are calculated as such.")
        self.import_mode = QComboBox()
        for k, t in (("auto", "use their orbitals when possible (else their geometry)"),
                     ("orbitals", "use their geometry and orbitals"),
                     ("geometry", "use only their geometry: start from scratch with the basis below")):
            self.import_mode.addItem(t, k)
        self.import_mode.setCurrentIndex(max(0, self.import_mode.findData(getattr(o, "import_mode", "auto"))))
        self.import_mode.setToolTip("Files of other programs. With their orbitals, the calculation starts from the "
                                    "wave function of that program (checked: orthonormal in the basis read). With "
                                    "the geometry only, CATRINA computes everything itself in the basis chosen below.")
        nf.addRow("Files of other programs", self.import_mode)
        nf.addRow("Basis set (from scratch)", self.basis)
        nf.addRow("Charge", self.charge)
        nf.addRow("Multiplicity", self.mult)
        wl.addLayout(nf)
        wl.addWidget(_hint("Structure files need nothing else: the reference orbitals are computed inside CATRINA "
                           "and every element up to Og (Z = 118) gets its proper finite nucleus. An ORCA .gbw "
                           "(ORCA 5 or 6) is read directly by CATRINA, so ORCA does not have to be installed here; "
                           "if it is (ORCA folder in Settings), its orca_2json is used and adds ORCA's relativistic "
                           "one-electron matrices to the checks."))
        tabs.addTab(w, "Wavefunctions")
        for f in files or []:
            self._append(f)

        # --- Atoms ---------------------------------------------------------------------
        a = QWidget(); af = QFormLayout(a)
        af.addRow(_hint("Every atom is always integrated: the sum of the atomic populations must give the "
                        "number of electrons, and that check certifies the result. Here you choose which atoms "
                        "get the detailed extra outputs."))
        self.detail_atoms = QLineEdit(o.detail_atoms)
        self.detail_atoms.setPlaceholderText("all   or   1,3,5-7")
        af.addRow("Basin paths and envelopes for", self.detail_atoms)
        self.lcp_atoms = QLineEdit(o.laplacian_cps_atoms)
        self.lcp_atoms.setPlaceholderText("all, none, or labels/numbers: O1,H2 or 1,2")
        af.addRow("Atomic Laplacian critical points for", self.lcp_atoms)
        self.lcp_core = QCheckBox("Also search the inner (core) shells")
        self.lcp_core.setChecked(o.laplacian_cps_core)
        af.addRow("", self.lcp_core)
        af.addRow(_hint("Atomic Laplacian critical points show where each atom concentrates charge (bonded and "
                        "lone-pair-like concentrations) and where it is depleted. They can also be computed "
                        "later from the 3D viewer."))
        tabs.addTab(a, "Atoms")

        # --- Method --------------------------------------------------------------------
        m = QWidget(); mf = QFormLayout(m)
        self.ham = QComboBox()
        for k, t in HAMILTONIANS.items():
            self.ham.addItem(t, k)
        self.ham.setCurrentIndex(max(0, list(HAMILTONIANS).index(o.hamiltonian) if o.hamiltonian in HAMILTONIANS else 0))
        mf.addRow("Four-component Hamiltonian", self.ham)
        crow = QWidget(); ch = QHBoxLayout(crow); ch.setContentsMargins(0, 0, 0, 0)
        chosen = [m for m in str(o.density or "none").split(",") if m in CORRELATED_METHODS]
        self.corr_checks = {}
        for k, t in CORRELATED_METHODS.items():
            c = QCheckBox(t); c.setChecked(k in chosen); self.corr_checks[k] = c; ch.addWidget(c)
        ch.addStretch(1)
        crow.setLayout(ch)
        mf.addRow("Correlated / excited states", crow)
        self.corr_roots = QSpinBox(); self.corr_roots.setRange(1, 50); self.corr_roots.setValue(int(o.correlation_roots or 1))
        self.corr_roots.setToolTip("Electronic states of CIS, CASCI, CASSCF (state-averaged), MRCISD, full CI and DMRG: "
                                   "the number of energy levels, 1 = ground state only, 2 = ground and first excited level. A degenerate "
                                   "level (e.g. a Kramers doublet) counts once and all its components are computed")
        mf.addRow("Electronic levels", self.corr_roots)
        self.corr_analysis = QComboBox()
        self.corr_analysis.addItem("Each degenerate level as one state (ensemble)", "manifold")
        self.corr_analysis.addItem("Every root separately", "roots")
        self.corr_analysis.setCurrentIndex(0 if o.correlation_state_analysis != "roots" else 1)
        mf.addRow("Degenerate states", self.corr_analysis)
        self.corr_ref = QComboBox()
        for k, t in CORRELATION_REFERENCES.items():
            self.corr_ref.addItem(t, k)
        self.corr_ref.setCurrentIndex(list(CORRELATION_REFERENCES).index(o.correlation_reference)
                                      if o.correlation_reference in CORRELATION_REFERENCES else 0)
        mf.addRow("Correlation Hamiltonian", self.corr_ref)
        self.corr_frozen = QSpinBox(); self.corr_frozen.setRange(0, 400); self.corr_frozen.setValue(int(o.correlation_frozen or 0))
        self.corr_frozen.setSpecialValueText("none")
        mf.addRow("Frozen core spinors", self.corr_frozen)
        self.corr_cas = QLineEdit(o.correlation_cas)
        self.corr_cas.setPlaceholderText("CASCI/CASSCF/MRCISD/DMRG: electrons,spinors (e.g. 2,4)")
        mf.addRow("Active space", self.corr_cas)
        self.corr_active = QLineEdit(o.correlation_active_spinors)
        self.corr_active.setPlaceholderText("optional: spinor numbers, e.g. 6,7,8,9 (default: Kramers pairs at the Fermi level)")
        mf.addRow("Active spinors", self.corr_active)
        self.corr_sharing = QComboBox()
        for k, t in SHARING_MODES.items():
            self.corr_sharing.addItem(t, k)
        self.corr_sharing.setCurrentIndex(list(SHARING_MODES).index(o.correlated_sharing)
                                          if o.correlated_sharing in SHARING_MODES else 0)
        mf.addRow("Localization/delocalization", self.corr_sharing)
        arow = QWidget(); ah = QHBoxLayout(arow); ah.setContentsMargins(0, 0, 0, 0)
        chosen_amf = [h for h in str(o.amf_comparison or "").split(",") if h]
        self.amf_checks = {}
        for k, t in TWO_COMPONENT_HAMILTONIANS.items():
            c = QCheckBox(t); c.setChecked(k in chosen_amf); self.amf_checks[k] = c; ah.addWidget(c)
        self.amf_qtaim = QCheckBox("analyse their densities"); self.amf_qtaim.setChecked(bool(o.amf_qtaim)); ah.addWidget(self.amf_qtaim)
        ah.addStretch(1)
        mf.addRow("Compare 2c Hamiltonians", arow)
        self.scf_states = QLineEdit(o.scf_states)
        self.scf_states.setPlaceholderText("e.g. rks/b3lyp, gks/pbe0/x2c1e, dks/b3lyp, uhf/sfx2c1e")
        self.scf_states.setToolTip("States of CATRINA's own SCF (RHF, UHF, GHF, RKS, UKS, GKS with the nr, sfx2c1e or "
                                   "x2c1e Hamiltonian; DHF and DKS four-component), computed in the same basis and "
                                   "analysed with the same QTAIM and property code as the Dirac-Hartree-Fock state")
        mf.addRow("Other SCF states", self.scf_states)
        self.scf_states_note = QLabel("")
        self.scf_states_note.setWordWrap(True)
        self.scf_states_note.setStyleSheet("color: #8a5a00;")
        mf.addRow("", self.scf_states_note)
        self.scf_states.textChanged.connect(self._scf_states_representation)
        self._scf_states_representation()
        # options that only matter for some choices are greyed out otherwise, so no control does nothing
        for c in list(self.corr_checks.values()) + list(self.amf_checks.values()):
            c.toggled.connect(self._sync_dependents)
        self.corr_roots.valueChanged.connect(self._sync_dependents)
        self._sync_dependents()
        mf.addRow(_hint("The 4c Dirac-Hartree-Fock density is always analysed. Each correlated method ticked here "
                        "is computed by CATRINA on the positive-energy spinors of that 4c state (spin-orbit and "
                        "Breit included) and analysed as an additional state, with localization and "
                        "delocalization indices from its pair density. Frozen core spinors come in pairs (2 per "
                        "shell: 2 for the 1s of O). Correlated densities are expensive: use them for small "
                        "molecules or freeze the core."))
        self.quality = QComboBox()
        for k, d in QUALITY_PRESETS.items():
            self.quality.addItem(d["label"], k)
        self.quality.setCurrentIndex(list(QUALITY_PRESETS).index(o.quality) if o.quality in QUALITY_PRESETS else 1)
        self.quality_help = _hint("")
        self.quality.currentIndexChanged.connect(
            lambda: self.quality_help.setText(QUALITY_PRESETS[self.quality.currentData()]["help"]))
        self.quality_help.setText(QUALITY_PRESETS[self.quality.currentData()]["help"])
        mf.addRow("How fine", self.quality)
        mf.addRow("", self.quality_help)
        self.integration = QComboBox()
        for k, lab in (("auto", "Auto (Proaim, then Promega where needed)"), ("proaim", "Proaim (fastest)"),
                       ("promega1", "Promega, 1st order"), ("promega5", "Promega, 5th order (most robust)")):
            self.integration.addItem(lab, k)
        _ik = getattr(o, "integration", "auto")
        self.integration.setCurrentIndex(max(0, [self.integration.itemData(i) for i in range(self.integration.count())].index(_ik)
                                             if _ik in ("auto", "proaim", "promega1", "promega5") else 0))
        self.integration.setToolTip("Algorithm that integrates the atomic basins, as in AIMAll: Proaim cuts the rays at "
                                    "the interatomic surfaces; Promega classifies them by gradient paths (1st or 5th "
                                    "order); Auto starts with the cheap one and escalates only where it fails.")
        mf.addRow("Basin integration", self.integration)
        tabs.addTab(m, "Method")

        # --- Properties ----------------------------------------------------------------
        p = QWidget(); pf = QFormLayout(p)
        self.maps = QCheckBox("Laplacian maps of the molecular planes (automatic)")
        self.maps.setChecked(o.laplacian_maps)
        pf.addRow(self.maps)
        self.planes = QLineEdit(" | ".join(o.extra_planes))
        self.planes.setPlaceholderText("extra planes separated by |, e.g. atoms:C1,C2,C3 | vectors:Au1;0,0,1;1,0,0")
        pf.addRow("Extra map planes", self.planes)
        row = QWidget(); rh = QGridLayout(row); rh.setContentsMargins(0, 0, 0, 0)
        self.cube_checks = {}
        for i, (k, lab) in enumerate(CUBE_CHOICES):
            c = QCheckBox(lab); c.setChecked(k in o.cubes); self.cube_checks[k] = c; rh.addWidget(c, i // 6, i % 6)
        pf.addRow("Cube files", row)
        self.cube_spacing = QDoubleSpinBox(); self.cube_spacing.setRange(0.05, 1.0); self.cube_spacing.setDecimals(3)
        self.cube_spacing.setValue(o.cube_spacing); self.cube_spacing.setSuffix(" bohr")
        pf.addRow("Cube spacing", self.cube_spacing)
        for c in self.cube_checks.values():
            c.toggled.connect(self._sync_dependents)
        self._sync_dependents()
        self.wfn = QCheckBox("Write the wavefunction folder (WFX, Molden, spinors)")
        self.wfn.setChecked(o.wavefunction_export)
        pf.addRow(self.wfn)
        pf.addRow(_hint("The standard QTAIM properties (charges, populations, localization and delocalization "
                        "indices, atomic dipoles, energies, critical-point descriptors) are always computed."))
        tabs.addTab(p, "Properties")

        # --- Other ---------------------------------------------------------------------
        x = QWidget(); xf = QFormLayout(x)
        self.threads = QSpinBox(); self.threads.setRange(0, max(1, os.cpu_count() or 64))
        self.threads.setValue(min(o.threads, self.threads.maximum())); self.threads.setSpecialValueText("automatic")
        self.threads.setToolTip("CPU cores for the whole run (--nprocs): PySCF/BLAS threads and QTAIM workers")
        xf.addRow("Cores", self.threads)
        try:
            import psutil as _ps
            _ram_gb = _ps.virtual_memory().total / 2**30
        except Exception:
            _ram_gb = 1024.0
        self.ram = QDoubleSpinBox(); self.ram.setRange(0.0, max(1.0, round(_ram_gb, 1))); self.ram.setDecimals(1)
        self.ram.setSingleStep(1.0); self.ram.setSuffix(" GB"); self.ram.setSpecialValueText("automatic")
        self.ram.setValue(min(float(getattr(o, "memory_gb", 0.0) or 0.0), self.ram.maximum()))
        self.ram.setToolTip("Memory for the whole run (--memory): SCF max_memory, QTAIM RAM guard, correlated methods")
        xf.addRow("RAM", self.ram)
        self.force_mem = QCheckBox("Run even if the memory estimate does not fit")
        self.force_mem.setChecked(bool(getattr(o, "force_memory", False)))
        self.force_mem.setToolTip("CATRINA estimates the memory of every stage before it runs. If a stage does not "
                                  "fit, it stops with the estimate and the memory it suggests; with this box ticked "
                                  "it runs anyway (--force-memory). The program is still stopped before the "
                                  "computer itself runs out of memory.")
        xf.addRow(self.force_mem)
        self.mem = QDoubleSpinBox(); self.mem.setRange(0.2, 0.95); self.mem.setSingleStep(0.05)
        self.mem.setValue(o.memory_fraction)
        xf.addRow("Fraction of that RAM for QTAIM", self.mem)
        self.gpu = QComboBox()
        for k, t in (("auto", "Automatic: the graphics card if it is correct and faster"),
                     ("on", "Always, if it passes the precision test"), ("off", "Never (processor only)")):
            self.gpu.addItem(t, k)
        self.gpu.setCurrentIndex(max(0, ["auto", "on", "off"].index(o.gpu) if o.gpu in ("auto", "on", "off") else 0))
        xf.addRow("Graphics card (GPU)", self.gpu)
        self.prio = QComboBox()
        for k, t in (("low", "Low: the computer stays responsive (recommended)"),
                     ("idle", "Idle: only when nothing else runs"), ("normal", "Normal")):
            self.prio.addItem(t, k)
        self.prio.setCurrentIndex(max(0, ["low", "idle", "normal"].index(o.priority)
                                      if o.priority in ("low", "idle", "normal") else 0))
        xf.addRow("Priority", self.prio)
        try:
            from catrina import hardware as _hw
            _hwtxt = _hw.describe()
        except Exception:
            _hwtxt = "unknown"
        xf.addRow(_hint("This computer: " + _hwtxt + ". CATRINA adapts the threads, the memory and the size of its "
                        "calculation blocks to it and keeps a reserve for the desktop. An NVIDIA card is used "
                        "through CuPy (pip install cupy-cuda12x) only after a double-precision self-test."))
        self.cleanup = QComboBox(); self.cleanup.addItems(["auto", "none", "full"])
        self.cleanup.setCurrentText(o.cleanup)
        xf.addRow("Clean temporary files", self.cleanup)
        xf.addRow(_hint("auto keeps the SCF and decoupled-density caches (a later run of the same molecule "
                        "starts from them) and removes intermediates."))
        self.extra = QLineEdit(o.extra_args)
        self.extra.setPlaceholderText("advanced engine options, e.g. --qtaim-plane none")
        xf.addRow("Extra engine options", self.extra)
        tabs.addTab(x, "Other")

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Run")
        bb.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        self.cluster_button = bb.addButton("Send to a cluster…", QDialogButtonBox.ActionRole)
        self.cluster_button.setToolTip("Write a job card with these options and submit it to Nibi, Miztli or any "
                                       "Slurm / LSF / PBS cluster")
        self.cluster_button.clicked.connect(self._send_to_cluster)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _append(self, f):
        f = str(Path(f).resolve())
        for i in range(self.files.count()):
            if self.files.item(i).data(Qt.UserRole) == f:
                return
        it = QListWidgetItem(f"{Path(f).name}    —    {Path(f).parent}")
        it.setData(Qt.UserRole, f)
        self.files.addItem(it)

    def _add(self):
        from catrina import wavefunction_io as _W
        fns, _ = QFileDialog.getOpenFileNames(self, "Inputs", "", _W.ALL_FILTER + ";;" + _W.WAVEFUNCTION_FILTER +
                                              ";;Structures (*.xyz *.mol *.sdf *.pdb *.mol2);;All files (*)")
        for f in fns:
            self._append(f)

    def _remove(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))

    def _accept(self):
        if self.files.count() == 0:
            self._add()
            if self.files.count() == 0:
                return
        problems = self.compatibility_problems()
        if problems:
            QMessageBox.warning(self, "Combination not available", "\n\n".join(problems))
            return
        self.accept()

    def _send_to_cluster(self):
        if self.files.count() == 0:
            self._add()
            if self.files.count() == 0:
                return
        problems = self.compatibility_problems()
        if problems:
            QMessageBox.warning(self, "Combination not available", "\n\n".join(problems))
            return
        from catrina.gui.cluster_dialog import ClusterDialog
        d = ClusterDialog(self, files=self.selected_files(), options=self.options())
        d.exec()

    def _scf_states_representation(self, *a):
        """Show how each extra state reaches the four-component layout (picture change) before it is run."""
        from catrina import electronic_state as es
        notes = []
        for spec in [x.strip() for x in self.scf_states.text().split(",") if x.strip()]:
            try:
                p = es.parse_state_spec(spec)
            except ValueError:
                continue
            h = "dc" if p["method"] in ("dhf", "dks") else p["hamiltonian"]
            if h in ("nr", "zora", "zora-so", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5"):
                notes.append(f"{spec}: {es._pc_label(h)}.")
        self.scf_states_note.setText("\n".join(notes))

    def compatibility_problems(self):
        """Combinations the engine would refuse, found before the calculation starts."""
        out = []
        native = any(not str(f).lower().endswith(".gbw") for f in self.selected_files())
        corr = any(c.isChecked() for c in self.corr_checks.values())
        if native and corr and self.corr_ref.currentData() == "x2c1e":
            out.append("The legacy X2C-1e correlation Hamiltonian needs the integrals of an ORCA .gbw file; "
                       "structure inputs and files of other programs are calculated natively. Choose the 4c no-pair or the molecular mean-field "
                       "X2C correlation Hamiltonian, or add an X2C-1e state under 'Other SCF states' (ghf/x2c1e).")
        from catrina import electronic_state as es
        for spec in [x.strip() for x in self.scf_states.text().split(",") if x.strip()]:
            try:
                p = es.parse_state_spec(spec); es.check(p["method"], p["hamiltonian"], "qtaim")
            except ValueError as exc:
                out.append(f"Other SCF states, '{spec}': {exc}")
        return out

    def selected_files(self):
        return [self.files.item(i).data(Qt.UserRole) for i in range(self.files.count())]

    def _sync_dependents(self, *_):
        from catrina.jobs import CAS_METHODS
        on = {k for k, c in self.corr_checks.items() if c.isChecked()}
        multi = on & {"cis", "casci", "casscf", "mrcisd", "fci", "dmrg"}
        for w in (self.corr_ref, self.corr_frozen, self.corr_sharing):
            w.setEnabled(bool(on))
        self.corr_roots.setEnabled(bool(multi))
        self.corr_analysis.setEnabled(bool(multi) and self.corr_roots.value() > 1)
        self.corr_cas.setEnabled(bool(on & CAS_METHODS))
        self.corr_active.setEnabled(bool(on & CAS_METHODS))
        self.amf_qtaim.setEnabled(any(c.isChecked() for c in self.amf_checks.values()))
        if hasattr(self, "cube_spacing"):
            self.cube_spacing.setEnabled(any(c.isChecked() for c in self.cube_checks.values()))

    def options(self) -> RunOptions:
        return RunOptions(
            hamiltonian=self.ham.currentData(),
            basis=self.basis.text().strip(), charge=self.charge.text().strip(),
            import_mode=self.import_mode.currentData() or "auto", multiplicity=self.mult.text().strip(),
            density=",".join(k for k, c in self.corr_checks.items() if c.isChecked()) or "none",
            correlation_reference=self.corr_ref.currentData(), correlation_frozen=self.corr_frozen.value(),
            correlation_cas=self.corr_cas.text().strip(), correlated_sharing=self.corr_sharing.currentData(),
            correlation_roots=self.corr_roots.value(), correlation_state_analysis=self.corr_analysis.currentData(),
            correlation_active_spinors=self.corr_active.text().strip(),
            amf_comparison=",".join(k for k, c in self.amf_checks.items() if c.isChecked()),
            amf_qtaim=self.amf_qtaim.isChecked(), scf_states=self.scf_states.text().strip(),
            quality=self.quality.currentData(), integration=self.integration.currentData(), detail_atoms=self.detail_atoms.text().strip() or "all",
            laplacian_cps_atoms=self.lcp_atoms.text().strip() or "none", laplacian_cps_core=self.lcp_core.isChecked(),
            laplacian_maps=self.maps.isChecked(),
            extra_planes=[s.strip() for s in self.planes.text().split("|") if s.strip()],
            cubes=[k for k, c in self.cube_checks.items() if c.isChecked()], cube_spacing=self.cube_spacing.value(),
            wavefunction_export=self.wfn.isChecked(), threads=self.threads.value(), memory_gb=self.ram.value(),
            force_memory=self.force_mem.isChecked(),
            memory_fraction=self.mem.value(), cleanup=self.cleanup.currentText(), gpu=self.gpu.currentData(),
            priority=self.prio.currentData(), extra_args=self.extra.text())
