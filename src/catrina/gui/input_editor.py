"""The CATRINA input-file window: write, check and run ORCA/Gaussian-style input files (catrina-job)."""
from __future__ import annotations

import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QProcess, QRegularExpression, QStringListModel, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QSyntaxHighlighter, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QComboBox, QCompleter, QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTabWidget,
                               QTextEdit, QVBoxLayout, QWidget)

H2 = "* xyz 0 1\n  H   0.000000   0.000000   0.000000\n  H   0.000000   0.000000   0.740000\n*\n"

TEMPLATES = [
    ("Single point", "# single point\n! PBE0 cc-pVDZ\n%pal nprocs 4 end\n%maxcore 2000\n\n" + H2),
    ("Optimization + frequencies", "# optimize, then harmonic frequencies and IR intensities\n"
                                   "! B3LYP def2-SVP Opt Freq TightSCF\n%pal nprocs 4 end\n\n" + H2),
    ("Opt, then natural orbitals and QTAIM (2 steps)",
     "# step 1: geometry; step 2: MP2 natural orbitals and QTAIM at that geometry\n"
     "! PBE0 cc-pVDZ Opt\n%pal nprocs 4 end\n%maxcore 2000\n\n" + H2 +
     "\n$new_job\n! HF MP2 NatOrbs QTAIM cc-pVTZ\n%qtaim\n  integration promega1\nend\n* read\n"),
    ("Relativistic + QED + correlation (CATRINA's own)",
     "# what other programs cannot chain in one input: scalar, spin-orbit and four-component correlation,\n"
     "# finite nuclei, vacuum polarization (Uehling), Gaunt/Breit and nuclear recoil\n"
     "! HF DKH2 cc-pVTZ-DK CCSD(T) FrozenCore\n%pal nprocs 4 end\n\n" + H2 +
     "\n$new_job\n! HF X2C dyall-v2z CCSD(T) Recoil              # two-component, spin-orbit\n"
     "\n$new_job\n! DHF dyall-v2z Gaunt Fermi QED Decontract MRCISD(2,4)   # four-component, active spinors\n"
     "%corr\n  nroots 3\nend\n"),
    ("Your own basis functions", "# basis functions written by hand (ORCA newgto syntax)\n! HF\n%basis\n"
                                 "  basis \"cc-pVDZ\"            # for the other elements\n  newgto H\n    S 3\n"
                                 "      1  3.42525091  0.15432897\n      2  0.62391373  0.53532814\n"
                                 "      3  0.16885540  0.44463454\n    P 1\n      1  0.80000000  1.00000000\n  end\n"
                                 "end\n\n" + H2),
    ("Four-component DKS + NMR-like properties", "# four-component Dirac-Kohn-Sham with the Gaunt interaction\n"
                                                 "! DKS PBE0 dyall-v2z Gaunt Fermi\n%pal nprocs 8 end\n%maxcore 4000\n\n"
                                                 + H2),
    ("UV-Vis spectrum in water", "# TDDFT excited states with implicit water\n! CAM-B3LYP def2-SVP CPCM(water)\n"
                                 "%tddft\n  nroots 10\nend\n\n" + H2),
    ("Restart from a checkpoint", "# geometry and starting orbitals from a .cchk of a previous run\n"
                                  "! PBE0 cc-pVTZ NMR\n%moinp \"h2_step1_rks.cchk\"\n* xyzfile 0 1 h2_step1_rks.cchk\n"),
    ("Charges and reactivity: Lowdin, Hirshfeld, Fukui + global descriptors",
     "# eight population schemes (--charges all) and the conceptual-DFT descriptors of --fukui:\n"
     "# I, A, mu = -(I+A)/2, eta = I - A, S = 1/eta, omega = mu^2/(2 eta), local softness s = S f\n"
     "! PBE0 def2-SVP Fukui\n%options\n  --charges lowdin,hirshfeld,mulliken\nend\n\n" + H2),
    ("The same job in CATRINA keywords (catrina-scf options)",
     "# no '!' line: the catrina-scf options themselves, one per line (catrina-scf --help lists them)\n"
     "%options\n  --method rks\n  --xc pbe0\n  --basis cc-pVDZ\n  --optimize\n  --frequencies\nend\n%pal nprocs 4 end\n\n"
     + H2),
    ("Job for a cluster (Nibi)", "# catrina-submit h2.cin   (the %cluster block sets the job)\n! PBE0 cc-pVDZ Opt\n"
                                 "%pal nprocs 16 end\n%maxcore 3000\n%cluster\n  cluster  nibi\n"
                                 "  account  def-yourpi\n  time     12:00:00\nend\n\n" + H2),
]


class Highlighter(QSyntaxHighlighter):
    def __init__(self, doc, dark=False):
        super().__init__(doc)

        def f(color, bold=False, italic=False):
            t = QTextCharFormat()
            t.setForeground(QColor(color))
            if bold:
                t.setFontWeight(QFont.Bold)
            t.setFontItalic(italic)
            return t
        self.rules = [
            (QRegularExpression(r"^\s*!.*"), f("#c0392b", True)),
            (QRegularExpression(r"^\s*%\w+"), f("#8e44ad", True)),
            (QRegularExpression(r"^\s*end\s*$", QRegularExpression.CaseInsensitiveOption), f("#8e44ad", True)),
            (QRegularExpression(r"^\s*newgto\b.*", QRegularExpression.CaseInsensitiveOption), f("#d35400", True)),
            (QRegularExpression(r"^\s*\*.*"), f("#1f7a4d", True)),
            (QRegularExpression(r"^\s*(\$new_job|--Link1--|\$step)\s*$", QRegularExpression.CaseInsensitiveOption),
             f("#d4a017", True)),
            (QRegularExpression(r"\"[^\"]*\""), f("#2e86c1")),
            (QRegularExpression(r"#.*$"), f("#8a8a8a", italic=True)),
        ]

    def highlightBlock(self, text):
        for rx, fmt in self.rules:
            it = rx.globalMatch(text)
            while it.hasNext():
                m = it.next()
                self.setFormat(m.capturedStart(), m.capturedLength(), fmt)


class CardEdit(QPlainTextEdit):
    """The card text with context completion: '!' keywords, %blocks, the keys of each block and the catrina-scf
    options inside %options (Ctrl+Space, or after two letters)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.completer = QCompleter(self)
        self.completer.setModel(QStringListModel([], self.completer))
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setCompletionMode(QCompleter.PopupCompletion)
        self.completer.setWidget(self)
        self.completer.activated.connect(self._insert)
        self.yaml_mode = False

    def _prefix(self):
        c = self.textCursor()
        line = c.block().text()[:c.positionInBlock()]
        m = re.search(r"([%$*!]?[-\w().,+*/]*)$", line)
        p = m.group(1) if m else ""
        return p[1:] if p.startswith("!") else p

    def _insert(self, word):
        c = self.textCursor()
        for _ in range(len(self._prefix())):
            c.deletePreviousChar()
        c.insertText(word)
        self.setTextCursor(c)

    def offer(self, force=False):
        from catrina import inputfile as IF
        if self.yaml_mode:
            return
        p = self._prefix()
        if not force and len(p) < 2:
            self.completer.popup().hide()
            return
        words = IF.suggestions(self.toPlainText(), self.textCursor().blockNumber(), p)
        if not words or (len(words) == 1 and words[0].lower() == p.lower()):
            self.completer.popup().hide()
            return
        self.completer.model().setStringList(words[:60])
        self.completer.setCompletionPrefix(p)
        r = self.cursorRect()
        r.setWidth(max(260, self.completer.popup().sizeHintForColumn(0) + 30))
        self.completer.complete(r)

    def keyPressEvent(self, e):
        pop = self.completer.popup()
        if pop.isVisible() and e.key() in (Qt.Key_Enter, Qt.Key_Return, Qt.Key_Tab, Qt.Key_Escape):
            e.ignore()
            return
        if e.key() == Qt.Key_Space and e.modifiers() & Qt.ControlModifier:
            self.offer(force=True)
            return
        super().keyPressEvent(e)
        if e.text() and (e.text().isalnum() or e.text() in "-%(*"):
            self.offer()
        elif pop.isVisible():
            pop.hide()


SYNTAXES = (("ORCA style  (! keywords, .cin)", "cin"), ("YAML  (.cin.yaml)", "yaml"), ("JSON  (.cin.json)", "json"))


class InputEditor(QDialog):
    def __init__(self, parent=None, path=None):
        super().__init__(parent)
        self.setWindowTitle("CATRINA input file")
        self.resize(1250, 800)
        self.path = Path(path) if path else None
        self.proc = None
        v = QVBoxLayout(self)
        from catrina.gui import theme as _T
        v.addWidget(_T.fret_band(20, _T.colors().get("accent2", "#9B1B30")))
        intro = QLabel("Write a calculation the way you would for ORCA or Gaussian: a <b>!</b> line of keywords, "
                       "<b>%</b>blocks, the molecule between <b>*</b> lines, and <b>$new_job</b> to chain steps "
                       "(the next step reads the geometry and orbitals of the previous one). Every step writes a "
                       "checkpoint (.cchk) to restart from. The same file runs here (<b>Run</b>), in a terminal "
                       "(<code>catrina-job file.cin</code>) or on a cluster (<code>catrina-submit file.cin</code>).")
        intro.setWordWrap(True)
        v.addWidget(intro)
        sp = QSplitter(Qt.Horizontal)
        v.addWidget(sp, 1)
        self.templates = QListWidget()
        for name, text in TEMPLATES:
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, text)
            self.templates.addItem(it)
        self.templates.itemClicked.connect(self._template)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel("<b>Start from</b>")); lv.addWidget(self.templates)
        kw = QLabel("<b>Keywords</b>: HF RHF UHF GHF DHF · any functional (PBE0, B3LYP, TPSS, CAM-B3LYP …) with "
                    "RKS/UKS/GKS/DKS · any basis of the Basis Set Exchange · X2C SFX2C DKH2 ZORA · RIJCOSX CD · "
                    "Opt Freq Raman NMR Polar EFG EPR IBO Fukui ELF Pauli IQA QTAIM · MP2 CISD QCISD(T) CCSD CCSD(T) FCI "
                    "CASSCF(n,m) NEVPT2(n,m) MRCISD(n,m) DMRG(n,m) NatOrbs UNO FrozenCore · DCG DCB Fermi QED "
                    "Recoil Decontract · "
                    "TD(n) TDA · CPCM(water) · Gaunt Breit Fermi Uehling · TightSCF DefGrid3<br><b>Blocks</b>: %pal "
                    "%maxcore %basis (newgto, decontract) %corr %nucleus %scf %tddft %freq %epr %elprop %cpcm %fde %pointcharges %aromaticity "
                    "%iqa %md %qtaim %moinp %options %cluster")
        kw.setWordWrap(True)
        kw.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lv.addWidget(kw)
        sp.addWidget(left)
        mid = QWidget(); mv = QVBoxLayout(mid); mv.setContentsMargins(0, 0, 0, 0)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("<b>Spelling</b>"))
        self.syntax = QComboBox()
        for label, key in SYNTAXES:
            self.syntax.addItem(label, key)
        self.syntax.setToolTip("The same calculation written three ways; switching converts the text. All three "
                               "give the same commands (see 'What CATRINA will run').")
        self.syntax.currentIndexChanged.connect(self._switch_syntax)
        self._syntax = "cin"
        srow.addWidget(self.syntax)
        srow.addWidget(QLabel("<span style='color:#7a6a58'>Ctrl+Space completes keywords, blocks and options; "
                              "the card is checked as you type.</span>"))
        srow.addStretch(1)
        mv.addLayout(srow)
        self.edit = CardEdit()
        f = QFont("DejaVu Sans Mono"); f.setStyleHint(QFont.Monospace); f.setPointSize(11)
        self.edit.setFont(f)
        self.edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.hl = Highlighter(self.edit.document())
        mv.addWidget(self.edit, 3)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        mv.addWidget(self.status)
        tabs = QTabWidget()
        self.preview = QPlainTextEdit(); self.preview.setReadOnly(True); self.preview.setFont(f)
        self.preview.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.output = QPlainTextEdit(); self.output.setReadOnly(True); self.output.setFont(f)
        self.output.setLineWrapMode(QPlainTextEdit.NoWrap)
        tabs.addTab(self.preview, "What CATRINA will run")
        tabs.addTab(self.output, "Output")
        self.tabs = tabs
        mv.addWidget(tabs, 2)
        sp.addWidget(mid)
        sp.setSizes([330, 920])
        row = QHBoxLayout()
        self.b_open = QPushButton("Open…"); self.b_save = QPushButton("Save as…")
        self.b_mol = QPushButton("Molecule from a file…")
        self.b_copy = QPushButton("Copy cluster command")
        self.b_run = QPushButton("Run"); self.b_run.setDefault(True)
        self.b_close = QPushButton("Close")
        for b in (self.b_open, self.b_save, self.b_mol, self.b_copy):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.b_run); row.addWidget(self.b_close)
        v.addLayout(row)
        self.b_open.clicked.connect(self.open_file)
        self.b_save.clicked.connect(self.save_as)
        self.b_mol.clicked.connect(self.molecule_from_file)
        self.b_copy.clicked.connect(self.copy_cluster)
        self.b_run.clicked.connect(self.run)
        self.b_close.clicked.connect(self.close)
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(400)
        self.timer.timeout.connect(self.check)
        self.edit.textChanged.connect(self.timer.start)
        if self.path and self.path.exists():
            self.load(self.path)
        else:
            self.edit.setPlainText(TEMPLATES[2][1])
        self.check()

    # ---------------------------------------------------------------------------------------- helpers
    def _template(self, it):
        self.syntax.blockSignals(True)
        self.syntax.setCurrentIndex(0)
        self.syntax.blockSignals(False)
        self._syntax = "cin"
        self.edit.yaml_mode = False
        self.edit.setPlainText(it.data(Qt.UserRole))

    def _base(self):
        return self.path.parent if self.path else Path(tempfile.gettempdir())

    def cin_text(self):
        """The card in the .cin spelling, whatever the editor shows."""
        from catrina import inputfile as IF
        text = self.edit.toPlainText()
        return IF.load_structured(text, "card") if self._syntax in ("yaml", "json") else text

    def _switch_syntax(self, _i):
        from catrina import inputfile as IF
        new = self.syntax.currentData()
        if new == self._syntax:
            return
        try:
            cin = self.cin_text()
            if new == "cin":
                out = cin
            else:
                steps = IF.parse(cin, "card")
                res = IF.resolve(IF.parse(cin, "card"), self._base(), "job")
                data = IF.steps_to_structured(steps, res)
                if new == "json":
                    import json
                    out = json.dumps(data, indent=2) + "\n"
                else:
                    import yaml
                    out = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        except Exception as exc:
            self.syntax.blockSignals(True)
            self.syntax.setCurrentIndex([k for _l, k in SYNTAXES].index(self._syntax))
            self.syntax.blockSignals(False)
            self.status.setText(f"<span style='color:#9B1B30'><b>✘</b> fix the card before converting: {exc}</span>")
            return
        self._syntax = new
        self.edit.yaml_mode = new != "cin"
        self.edit.setPlainText(out)

    def _mark_error(self, exc):
        """Underline the line named in the message ('line N')."""
        m = re.search(r"line (\d+)", str(exc))
        sel = []
        if m and self._syntax == "cin":
            blk = self.edit.document().findBlockByNumber(int(m.group(1)) - 1)
            if blk.isValid():
                es = QTextEdit.ExtraSelection()
                es.format.setBackground(QColor("#F6D7D2"))
                es.format.setProperty(QTextCharFormat.FullWidthSelection, True)
                es.cursor = QTextCursor(blk)
                sel.append(es)
        self.edit.setExtraSelections(sel)

    def check(self):
        from catrina import inputfile as IF
        name = self.path.name.split(".")[0] if self.path else "job"
        try:
            text = self.cin_text()
            steps = IF.parse(text, self.path.name if self.path else "input")
            res = IF.resolve(steps, self._base(), name)
            cmds = IF.commands(steps, self._base(), name, nprocs=res.get("cores"), memory_mb=res.get("memory_mb"))
            IF._validate(cmds)
        except Exception as exc:
            self.ok = False
            self.status.setText(f"<span style='color:#9B1B30'><b>✘</b> {exc}</span>")
            self._mark_error(exc)
            self.b_run.setEnabled(False)
            return False
        self.edit.setExtraSelections([])
        self.ok = True
        self.status.setText(f"<span style='color:#1f7a4d'><b>✔</b> {len(steps)} step(s) - "
                            + "; ".join(f"step {s.number}: {s.method}{'/' + s.xc if s.xc else ''} {s.basis}"
                                        + (" + QTAIM" if s.engine_args is not None else "") for s in steps)
                            + "</span>")
        lines = []
        for st, cs in zip(steps, cmds):
            lines.append(f"# step {st.number}")
            lines += [" ".join(shlex.quote(x) for x in c) for c in cs]
        ext = {"cin": ".cin", "yaml": ".cin.yaml", "json": ".cin.json"}[self._syntax]
        lines += ["", "# in a terminal:", f"catrina-job {name}{ext}",
                  "# on a cluster (resources from %pal / %maxcore / %cluster, or give them):",
                  f"catrina-submit {name}{ext} --cluster nibi --account def-yourpi --time 24:00:00"]
        self.preview.setPlainText("\n".join(lines))
        self.b_run.setEnabled(self.proc is None)
        return True

    def open_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Open a CATRINA input", str(self._base()),
                                           "CATRINA inputs (*.cin *.inp *.cin.yaml *.cin.yml *.cin.json);;All files (*)")
        if f:
            self.path = Path(f)
            self.load(self.path)
            self.setWindowTitle(f"CATRINA input file - {self.path.name}")

    def load(self, path):
        key = "json" if path.name.lower().endswith(".json") else \
            "yaml" if path.name.lower().endswith((".yaml", ".yml")) else "cin"
        self.syntax.blockSignals(True)
        self.syntax.setCurrentIndex([k for _l, k in SYNTAXES].index(key))
        self.syntax.blockSignals(False)
        self._syntax = key
        self.edit.yaml_mode = key != "cin"
        self.edit.setPlainText(path.read_text(errors="replace"))

    def save_as(self):
        ext = {"cin": ".cin", "yaml": ".cin.yaml", "json": ".cin.json"}[self._syntax]
        f, _ = QFileDialog.getSaveFileName(self, "Save the input", str(self.path or (self._base() / f"job{ext}")),
                                           f"CATRINA inputs (*{ext})")
        if f:
            self.save(Path(f))

    def save(self, path):
        ext = {"cin": ".cin", "yaml": ".cin.yaml", "json": ".cin.json"}[self._syntax]
        if not path.name.lower().endswith(ext):
            path = path.with_name(path.name.split(".")[0] + ext)
        path.write_text(self.edit.toPlainText().rstrip() + "\n")
        self.path = path
        self.setWindowTitle(f"CATRINA input file - {path.name}")
        self.check()
        return path

    def molecule_from_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Molecule", str(self._base()),
                                           "Structures and files of other programs (*.xyz *.mol *.sdf *.pdb *.gbw "
                                           "*.fchk *.molden *.wfx *.cchk *.out *.log);;All files (*)")
        if f:
            self.insert_molecule(f)

    def insert_molecule(self, f):
        from catrina import molecule as M
        m = M.load(f)
        import numpy as np
        xyz = np.asarray(m.coords_bohr) * 0.529177210903
        block = f"* xyz {m.charge} {m.multiplicity}\n" + "".join(
            f"  {s:<3s}{x:14.8f}{y:14.8f}{z:14.8f}\n" for s, (x, y, z) in zip(m.symbols, xyz)) + "*\n"
        text = self.edit.toPlainText()
        if self._syntax != "cin":
            self.syntax.setCurrentIndex(0)
            text = self.edit.toPlainText()
        new = re.sub(r"(?ms)^\s*\*\s*xyz\b.*?^\s*\*\s*$\n?", block, text, count=1)
        self.edit.setPlainText(new if new != text else text.rstrip() + "\n\n" + block)

    def copy_cluster(self):
        name = self.path.name if self.path else "job.cin"
        QGuiApplication.clipboard().setText(f"catrina-submit {name} --cluster nibi --account def-yourpi "
                                            f"--time 24:00:00")

    def run(self):
        if not self.check():
            return
        if self.path is None:
            f, _ = QFileDialog.getSaveFileName(self, "Save the input before running it",
                                               str(Path.home() / "job.cin"), "CATRINA inputs (*.cin)")
            if not f:
                return
            self.save(Path(f))
        else:
            self.save(self.path)
        from catrina import programs
        cmd = programs.command("catrina-job", [str(self.path)])
        self.output.clear()
        self.tabs.setCurrentWidget(self.output)
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(self.path.parent))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.output.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
                                                .rstrip("\n")))
        self.proc.finished.connect(self._finished)
        self.b_run.setEnabled(False)
        self.proc.start(cmd[0], cmd[1:])

    def _finished(self, code, _status):
        self.output.appendPlainText(f"\n{'✔ finished' if code == 0 else '✘ failed'} (return code {code}); "
                                    f"output {self.path.name.split('.')[0]}.out")
        self.last_rc = code
        self.proc = None
        self.b_run.setEnabled(True)

    def closeEvent(self, e):
        if self.proc is not None:
            if QMessageBox.question(self, "CATRINA", "A calculation is running. Stop it?") != QMessageBox.Yes:
                e.ignore()
                return
            self.proc.kill()
        super().closeEvent(e)
