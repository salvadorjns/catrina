"""Examples gallery: every kind of calculation CATRINA performs, ready to run, with what it computes, how to read
the result and the output recorded when the manual was built.

The examples come from catrina.examples (the same catalog as the manual and ``catrina-examples``). Each one
runs in <base folder>/<example id>; the command can be edited before running, and the example molecule can be
replaced by any structure file.
"""
from __future__ import annotations

import html
import json
import shlex
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QGuiApplication
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QSplitter, QTabWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from catrina import examples as X
from catrina.gui import theme

RECORDED = theme.RESOURCES / "examples_recorded.json"


def recorded():
    try:
        return json.loads(RECORDED.read_text())
    except Exception:  # noqa: BLE001 - optional file
        return {}


class ExamplesDialog(QDialog):
    """Browse, adapt and run the worked examples."""
    open_results = Signal(str)          # a QTAIM results folder to open in the main window
    plot_results = Signal(str)          # a catrina-scf JSON to open in Plot Studio

    def __init__(self, parent=None, base=None):
        super().__init__(parent)
        self.setWindowTitle("CATRINA – Examples gallery")
        self.resize(1250, 820)
        self.base = Path(base or Path.home() / "CATRINA_examples")
        self.rec = recorded()
        self.proc = None
        self.ex = None
        lay = QVBoxLayout(self)
        head = QLabel("<b>Every calculation CATRINA can do, as a ready-to-run example.</b> Pick one on the left, "
                      "read what it computes, edit the command or use your own molecule, and press Run. "
                      "The same examples are explained in the manual (Part “Worked examples”).")
        head.setWordWrap(True)
        lay.addWidget(head)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        for key, title, exs in X.by_category():
            top = QTreeWidgetItem([title])
            top.setFlags(Qt.ItemIsEnabled)
            f = top.font(0); f.setBold(True); top.setFont(0, f)
            for e in exs:
                it = QTreeWidgetItem([e.title + ("  ⏱" if e.slow else "")])
                it.setData(0, Qt.UserRole, e.id)
                it.setToolTip(0, e.command)
                top.addChild(it)
            self.tree.addTopLevelItem(top)
        self.tree.expandAll()
        self.tree.currentItemChanged.connect(self._chosen)
        split.addWidget(self.tree)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        self.info = QTextBrowser()
        self.info.setOpenExternalLinks(True)
        rv.addWidget(self.info, 2)
        row = QHBoxLayout()
        row.addWidget(QLabel("Command:"))
        self.cmd = QLineEdit()
        self.cmd.setFont(QFont("monospace"))
        row.addWidget(self.cmd, 1)
        rv.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Folder:"))
        self.folder = QLineEdit()
        row.addWidget(self.folder, 1)
        b = QPushButton("Choose…"); b.clicked.connect(self._choose_folder); row.addWidget(b)
        rv.addLayout(row)
        row = QHBoxLayout()
        self.b_mol = QPushButton("Use my structure…"); self.b_mol.clicked.connect(self._my_structure)
        self.b_run = QPushButton("Run"); self.b_run.setProperty("role", "primary"); self.b_run.clicked.connect(self.run)
        self.b_stop = QPushButton("Stop"); self.b_stop.clicked.connect(self.stop); self.b_stop.setEnabled(False)
        self.b_copy = QPushButton("Copy command"); self.b_copy.clicked.connect(self._copy)
        self.b_open = QPushButton("Open folder"); self.b_open.clicked.connect(self._open_folder)
        self.b_plot = QPushButton("Plot Studio"); self.b_plot.clicked.connect(self._plot)
        self.b_res = QPushButton("Open QTAIM results"); self.b_res.clicked.connect(self._results)
        for w in (self.b_mol, self.b_run, self.b_stop, self.b_copy, self.b_open, self.b_plot, self.b_res):
            row.addWidget(w)
        row.addStretch(1)
        rv.addLayout(row)
        self.out_tabs = QTabWidget()
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setFont(QFont("monospace"))
        self.expected = QPlainTextEdit(); self.expected.setReadOnly(True); self.expected.setFont(QFont("monospace"))
        self.out_tabs.addTab(self.log, "Output of this run")
        self.out_tabs.addTab(self.expected, "Output recorded for the manual")
        rv.addWidget(self.out_tabs, 3)
        split.addWidget(right)
        split.setSizes([420, 980])
        first = self.tree.topLevelItem(0).child(0)
        self.tree.setCurrentItem(first)

    # ------------------------------------------------------------------ selection
    def select(self, ex_id):
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                if top.child(j).data(0, Qt.UserRole) == ex_id:
                    self.tree.setCurrentItem(top.child(j))
                    return True
        return False

    def _chosen(self, cur, prev):
        if cur is None or cur.data(0, Qt.UserRole) is None:
            return
        self.ex = X.BY_ID[cur.data(0, Qt.UserRole)]
        e = self.ex
        c = theme.colors()
        outs = "".join(f"<li><code>{html.escape(a)}</code> — {html.escape(b)}</li>" for a, b in e.outputs)
        needs = (f"<p><b>Run first:</b> {', '.join(X.BY_ID[n].title for n in e.needs)} (its results are read from "
                 f"the sibling folder).</p>" if e.needs else "")
        rec = self.rec.get(e.id)
        when = (f"<p style='color:{c['muted']}'>Recorded run for the manual: {rec['seconds']:.0f} s on 2 CPU cores, "
                f"{rec['date']}.</p>" if rec else "")
        self.info.setHtml(
            f"<h2>{html.escape(e.title)}</h2>"
            f"<p><b>What it computes.</b> {html.escape(e.computes)}</p>"
            f"<p><b>How to read the result.</b> {html.escape(e.read)}</p>"
            + (f"<p><b>Output files.</b></p><ul>{outs}</ul>" if outs else "") + needs
            + (f"<p><b>In the main window.</b> {html.escape(e.gui)}</p>" if e.gui else "") + when)
        self.cmd.setText(e.command)
        self.folder.setText(str(self.base / e.id))
        self.expected.setPlainText("\n".join(rec["excerpt"]) + ("\n\n" + "\n\n".join(
            f"--- {k} ---\n" + "\n".join(v) for k, v in rec.get("shown", {}).items()) if rec.get("shown") else "")
            if rec else "No recorded output for this example in this installation.")
        self.b_plot.setEnabled(e.program == "catrina-scf")
        self.b_res.setEnabled(e.program == "catrina-engine")
        self.log.clear()

    # ------------------------------------------------------------------ actions
    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for the example", self.folder.text())
        if d:
            self.folder.setText(d)

    def _my_structure(self):
        if not self.ex or not self.ex.files:
            return
        path = QFileDialog.getOpenFileName(self, "Structure", "", "Structures (*.xyz *.mol *.sdf *.pdb)")[0]
        if path:
            self.use_structure(path)

    def use_structure(self, path):
        """Replace the example molecule (its first structure file) in the command by this file."""
        old = next((f for f in self.ex.files if f.endswith((".xyz", ".mol", ".sdf", ".pdb"))), None)
        if old is None:
            return
        folder = Path(self.folder.text())
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / Path(path).name
        if Path(path).resolve() != dest.resolve():
            shutil.copy(path, dest)
        toks = shlex.split(self.cmd.text())
        self.cmd.setText(" ".join(shlex.quote(dest.name if t == old else t) for t in toks))
        self.log.appendPlainText(f"The example molecule {old} is replaced by {dest.name}. Check charge, "
                                 f"multiplicity and atom numbers in the command for your molecule.")

    def _copy(self):
        QGuiApplication.clipboard().setText(self.cmd.text())

    def _open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text()))

    def argv(self):
        toks = shlex.split(self.cmd.text())
        if not toks or toks[0] not in X.MODULE:
            raise ValueError(f"the command must start with one of {', '.join(X.MODULE)}")
        return [sys.executable, "-m", X.MODULE[toks[0]]] + toks[1:]

    def run(self):
        if self.ex is None or self.proc is not None:
            return
        try:
            argv = self.argv()
        except ValueError as e:
            self.log.appendPlainText(str(e)); return
        folder = Path(self.folder.text())
        X.write_inputs(self.ex, folder)
        for n in self.ex.needs:
            if not (folder.parent / n).exists():
                self.log.appendPlainText(f"note: this example reads the results of '{X.BY_ID[n].title}' from "
                                         f"{folder.parent / n}; run that example first.")
        self.log.clear()
        self.out_tabs.setCurrentWidget(self.log)
        self.log.appendPlainText(f"$ {self.cmd.text()}\n(in {folder})\n")
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        pkg = str(Path(X.__file__).resolve().parents[1])
        env.insert("PYTHONPATH", pkg + ((":" + env.value("PYTHONPATH")) if env.contains("PYTHONPATH") else ""))
        env.insert("MPLBACKEND", "Agg")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(folder))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.proc.start(argv[0], argv[1:])
        self.b_run.setEnabled(False); self.b_stop.setEnabled(True)

    def _read(self):
        self.log.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip("\n"))

    def _done(self, code, status):
        self.log.appendPlainText(f"\nfinished with return code {code}. Files are in {self.folder.text()}.")
        self.proc = None
        self.b_run.setEnabled(True); self.b_stop.setEnabled(False)

    def stop(self):
        if self.proc is not None:
            self.proc.kill()

    def _json(self):
        jsons = sorted(Path(self.folder.text()).glob("*_scf.json"))
        return str(jsons[0]) if jsons else None

    def _plot(self):
        j = self._json()
        if j:
            self.plot_results.emit(j)
        else:
            self.log.appendPlainText("No catrina-scf result in the folder yet: run the example first.")

    def _results(self):
        arts = sorted(Path(self.folder.text()).glob("*_catrina_v*_artifacts"))
        if arts:
            self.open_results.emit(str(arts[0]))
        else:
            self.log.appendPlainText("No QTAIM results in the folder yet: run the example first.")
