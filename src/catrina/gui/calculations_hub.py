"""Calculations hub: one button for every calculation CATRINA can do, each opening a form that asks for the
files and options it needs, shows the exact command, runs it with a live log and lists the results.

The calculations are those of catrina.calculations (the same catalog as the Calculate menu). Engine (QTAIM)
calculations continue in the Run QTAIM dialog with the right options preset, so they use the calculation
queue and the progress window.
"""
from __future__ import annotations

import html
import shutil
import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDoubleValidator, QFont, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from catrina import calculations as K
from catrina import examples as X
from catrina.gui import theme

MODULE = dict(X.MODULE)


def _label(text, wrap=True, muted=False, size=None, bold=False):
    w = QLabel(text)
    w.setWordWrap(wrap)
    w.setTextFormat(Qt.RichText)
    c = theme.colors()
    st = []
    if muted:
        st.append(f"color:{c['muted']}")
    if size:
        st.append(f"font-size:{size}pt")
    if bold:
        st.append("font-weight:600")
    if st:
        w.setStyleSheet(";".join(st))
    return w


def _dot(colour):
    from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
    pm = QPixmap(16, 16)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(colour))
    p.setPen(Qt.NoPen)
    p.drawEllipse(2, 2, 12, 12)
    p.end()
    return QIcon(pm)


def _is_dialog(calc) -> bool:
    """Engine calculations that continue in the Run QTAIM dialog."""
    return calc.program == "catrina-engine" and not calc.fixed


# ------------------------------------------------------------------------------------------------ cards
class Card(QFrame):
    """A large, keyboard-accessible button for one calculation."""
    clicked = Signal(str)

    def __init__(self, calc: K.Calc, colour: str, parent=None):
        super().__init__(parent)
        self.calc = calc
        self.setObjectName("calcCard")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)
        c = theme.colors()
        self.setStyleSheet(
            f"QFrame#calcCard {{ background:{c['bg2']}; border:1px solid {c['border']}; border-left:6px solid {colour};"
            f" border-radius:10px; }}"
            f"QFrame#calcCard:hover {{ background:{c['bg3']}; }}"
            f"QFrame#calcCard:focus {{ border:2px solid {c['accent']}; border-left:6px solid {colour}; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 12, 10)
        v.setSpacing(4)
        tag = {"catrina-engine": "QTAIM engine", "": "window"}.get(calc.program, calc.program)
        title = _label(f"<b>{html.escape(calc.title)}</b>", size=11)
        v.addWidget(title)
        v.addWidget(_label(html.escape(calc.summary), muted=True))
        v.addStretch(1)
        foot = _label(f"<span style='color:{colour}'>●</span> {html.escape(tag)}"
                      + ("  ·  ⏱ takes a while" if calc.slow else ""), muted=True, size=8)
        v.addWidget(foot)
        self.setMinimumSize(250, 118)
        self.setAccessibleName(calc.title)
        self.setAccessibleDescription(calc.summary)
        self.setToolTip(f"{calc.title}\n{calc.summary}")

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton and self.rect().contains(ev.position().toPoint()):
            self.clicked.emit(self.calc.id)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit(self.calc.id)
        else:
            super().keyPressEvent(ev)


# ------------------------------------------------------------------------------------------------ fields
class FieldEditor(QWidget):
    """Editor of one form field; ``value()`` / ``set_value()``."""
    changed = Signal()

    def __init__(self, f: K.Field, parent=None):
        super().__init__(parent)
        self.f = f
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        k = f.kind
        if k in ("file", "save", "text", "smiles", "float"):
            self.w = QLineEdit()
            self.w.textChanged.connect(self.changed)
            if k == "float":
                self.w.setValidator(QDoubleValidator())
            if k in ("file", "save"):
                self.w.setPlaceholderText(f.filter or "file")
                b = QPushButton("Browse…" if k == "file" else "Save as…")
                b.setAccessibleName(f"Choose {f.label}")
                b.clicked.connect(self._browse)
                h.addWidget(self.w, 1)
                h.addWidget(b)
                self.browse = b
            else:
                h.addWidget(self.w, 1)
        elif k == "files":
            self.w = QListWidget()
            self.w.setSelectionMode(QAbstractItemView.ExtendedSelection)
            self.w.setMaximumHeight(96)
            col = QVBoxLayout()
            b = QPushButton("Add…"); b.clicked.connect(self._browse); b.setAccessibleName(f"Add {f.label}")
            r = QPushButton("Remove"); r.clicked.connect(self._remove)
            col.addWidget(b); col.addWidget(r); col.addStretch(1)
            h.addWidget(self.w, 1)
            h.addLayout(col)
            self.browse = b
        elif k == "choice":
            self.w = QComboBox()
            for ch in f.choices:
                self.w.addItem(ch or "(none)", ch)
            self.w.currentIndexChanged.connect(self.changed)
            h.addWidget(self.w)
            h.addStretch(1)
        elif k == "int":
            self.w = QSpinBox()
            self.w.setRange(-1000, 1000000)
            self.w.valueChanged.connect(self.changed)
            h.addWidget(self.w)
            h.addStretch(1)
        elif k == "bool":
            self.w = QCheckBox(f.label)
            self.w.toggled.connect(self.changed)
            h.addWidget(self.w)
            h.addStretch(1)
        else:
            raise ValueError(k)
        self.w.setAccessibleName(f.label)
        if f.help:
            self.w.setToolTip(f.help)
            self.w.setAccessibleDescription(f.help)
        self.set_value(f.default)

    def _browse(self):
        k = self.f.kind
        start = str(Path(self.value()).parent) if k in ("file", "save") and self.value() else str(Path.home())
        if k == "file":
            p = QFileDialog.getOpenFileName(self, self.f.label, start, self.f.filter + ";;All files (*)")[0]
            if p:
                self.set_value(p)
        elif k == "save":
            p = QFileDialog.getSaveFileName(self, self.f.label, str(Path(start) / (self.value() or "")),
                                            self.f.filter + ";;All files (*)")[0]
            if p:
                self.set_value(p)
        elif k == "files":
            for p in QFileDialog.getOpenFileNames(self, self.f.label, start, self.f.filter + ";;All files (*)")[0]:
                self.w.addItem(p)
            self.changed.emit()

    def _remove(self):
        for it in self.w.selectedItems():
            self.w.takeItem(self.w.row(it))
        self.changed.emit()

    def value(self):
        k = self.f.kind
        if k in ("file", "save", "text", "smiles"):
            return self.w.text().strip()
        if k == "float":
            try:
                return float(self.w.text())
            except ValueError:
                return self.w.text()
        if k == "files":
            return [self.w.item(i).text() for i in range(self.w.count())]
        if k == "choice":
            return self.w.currentData()
        if k == "int":
            return self.w.value()
        return self.w.isChecked()

    def set_value(self, v):
        k = self.f.kind
        if k in ("file", "save", "text", "smiles"):
            self.w.setText("" if v is None else str(v))
        elif k == "float":
            self.w.setText("" if v is None else f"{v:g}" if isinstance(v, float) else str(v))
        elif k == "files":
            self.w.clear()
            for x in v or []:
                self.w.addItem(str(x))
        elif k == "choice":
            i = self.w.findData(v)
            self.w.setCurrentIndex(max(i, 0))
        elif k == "int":
            self.w.setValue(int(v or 0))
        elif k == "bool":
            self.w.setChecked(bool(v))


# ------------------------------------------------------------------------------------------------ hub
class CalculationsHub(QDialog):
    open_results = Signal(str)            # QTAIM results folder
    plot_results = Signal(str)            # catrina-scf JSON for Plot Studio
    run_qtaim = Signal(list, dict)        # files, RunOptions preset
    action = Signal(str)                  # a window of the interface (generate, plot_studio, vtk, examples)

    def __init__(self, parent=None, base=None):
        super().__init__(parent)
        self.setWindowTitle("CATRINA – Calculations")
        self.resize(1280, 860)
        self.base = Path(base or Path.home() / "CATRINA_runs")
        self.calc = None
        self.editors = {}
        self.proc = None
        self.cards = []
        c = theme.colors()
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)

        # ---------------- left: search + categories
        left = QVBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search calculations…  (Ctrl+F)")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search calculations")
        self.search.textChanged.connect(self._filter)
        QShortcut(QKeySequence.Find, self, activated=lambda: (self.search.setFocus(), self.search.selectAll()))
        left.addWidget(self.search)
        self.cats = QListWidget()
        self.cats.setAccessibleName("Categories")
        it = QListWidgetItem("All calculations")
        it.setData(Qt.UserRole, "")
        self.cats.addItem(it)
        for key, title, desc, colour, calcs in K.by_category():
            it = QListWidgetItem(_dot(colour), f"{title}   ({len(calcs)})")
            it.setData(Qt.UserRole, key)
            it.setToolTip(desc)
            self.cats.addItem(it)
        self.cats.setCurrentRow(0)
        self.cats.currentRowChanged.connect(lambda _r: self._filter())
        self.cats.setMaximumWidth(260)
        left.addWidget(self.cats, 1)
        left.addWidget(_label(f"{sum(1 for x in K.CALCS)} calculations. Each one asks for the files it needs, "
                              "shows the command and runs it here.", muted=True, size=8))
        root.addLayout(left)

        # ---------------- right: stacked pages
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
        # page 0: the cards
        p0 = QWidget()
        v0 = QVBoxLayout(p0)
        v0.setContentsMargins(6, 0, 0, 0)
        v0.addWidget(_label("<b>What do you want to calculate?</b>", size=16))
        v0.addWidget(_label("Pick a calculation. A form asks for the molecule or files it needs (with the formats "
                            "accepted), the important options come prefilled, and the exact command is shown before "
                            "anything runs.", muted=True))
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        self.grid_host = QWidget()
        self.grid_v = QVBoxLayout(self.grid_host)
        self.sections = []
        for key, title, desc, colour, calcs in K.by_category():
            head = _label(f"<span style='color:{colour}; font-size:15pt'>●</span> <b style='font-size:13pt'>"
                          f"{html.escape(title)}</b> <span style='color:{c['muted']}'>— {html.escape(desc)}</span>")
            grid = QGridLayout()
            grid.setSpacing(10)
            box = QWidget()
            box.setLayout(grid)
            cards = []
            for i, calc in enumerate(calcs):
                card = Card(calc, colour)
                card.clicked.connect(self.open_calc)
                cards.append(card)
                self.cards.append(card)
            self.grid_v.addWidget(head)
            self.grid_v.addWidget(box)
            self.sections.append((key, head, box, grid, cards))
        self.grid_v.addStretch(1)
        sc.setWidget(self.grid_host)
        v0.addWidget(sc, 1)
        self.stack.addWidget(p0)
        self._layout_cards()

        # page 1: the form
        p1 = QWidget()
        v1 = QVBoxLayout(p1)
        v1.setContentsMargins(6, 0, 0, 0)
        top = QHBoxLayout()
        back = QToolButton()
        back.setText("←  All calculations")
        back.setToolButtonStyle(Qt.ToolButtonTextOnly)
        back.setAccessibleName("Back to all calculations")
        back.clicked.connect(self.show_cards)
        QShortcut(QKeySequence(Qt.Key_Escape), p1, activated=self.show_cards)
        top.addWidget(back)
        top.addStretch(1)
        v1.addLayout(top)
        self.f_title = _label("", size=16, bold=True)
        self.f_summary = _label("", muted=True)
        v1.addWidget(self.f_title)
        v1.addWidget(self.f_summary)
        split = QSplitter(Qt.Vertical)
        v1.addWidget(split, 1)
        upper = QWidget()
        uv = QVBoxLayout(upper)
        uv.setContentsMargins(0, 0, 0, 0)
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QFrame.NoFrame)
        uv.addWidget(self.form_scroll, 1)
        self.more = QToolButton()
        self.more.setText("More options  ▸")
        self.more.setCheckable(True)
        self.more.setAutoRaise(True)
        self.more.setAccessibleName("Show more options")
        self.more_body = QWidget()
        mv = QVBoxLayout(self.more_body)
        mv.setContentsMargins(18, 0, 0, 0)
        row = QHBoxLayout()
        self.extra = QLineEdit()
        self.extra.setPlaceholderText("extra command-line options, e.g. --grid-level 5 --max-iter 200")
        self.extra.setAccessibleName("Extra options")
        self.extra.textChanged.connect(self._update_cmd)
        row.addWidget(self.extra, 1)
        self.b_allopts = QPushButton("All options…")
        self.b_allopts.setToolTip("Every option of the program, with its explanation; double-click to add it")
        self.b_allopts.clicked.connect(self._all_options)
        row.addWidget(self.b_allopts)
        mv.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Run folder:"))
        self.folder = QLineEdit()
        self.folder.setAccessibleName("Run folder")
        row.addWidget(self.folder, 1)
        b = QPushButton("Choose…"); b.clicked.connect(self._choose_folder)
        row.addWidget(b)
        mv.addLayout(row)
        self.more.toggled.connect(self.more_body.setVisible)
        self.more.toggled.connect(lambda on: self.more.setText("More options  ▾" if on else "More options  ▸"))
        self.more_body.setVisible(False)
        uv.addWidget(self.more)
        uv.addWidget(self.more_body)
        self.cmd = QLineEdit()
        self.cmd.setReadOnly(True)
        self.cmd.setFont(QFont("monospace"))
        self.cmd.setAccessibleName("Command that will run")
        cr = QHBoxLayout()
        cr.addWidget(QLabel("Command:"))
        cr.addWidget(self.cmd, 1)
        uv.addLayout(cr)
        self.problems = _label("")
        uv.addWidget(self.problems)
        br = QHBoxLayout()
        self.b_run = QPushButton("Run")
        self.b_run.setProperty("role", "primary")
        self.b_run.setMinimumWidth(130)
        self.b_run.setShortcut("Ctrl+Return")
        self.b_run.setToolTip("Run (Ctrl+Enter)")
        self.b_run.clicked.connect(self.run)
        self.b_stop = QPushButton("Stop"); self.b_stop.setEnabled(False); self.b_stop.clicked.connect(self.stop)
        self.b_example = QPushButton("Fill with the example")
        self.b_example.setToolTip("Use the example molecule and settings of the manual")
        self.b_example.clicked.connect(self.fill_example)
        self.b_copy = QPushButton("Copy command"); self.b_copy.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.cmd.text()))
        self.b_folder = QPushButton("Open folder"); self.b_folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text())))
        for w in (self.b_run, self.b_stop, self.b_example, self.b_copy, self.b_folder):
            br.addWidget(w)
        br.addStretch(1)
        uv.addLayout(br)
        split.addWidget(upper)
        lower = self.lower = QSplitter(Qt.Horizontal)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("monospace"))
        self.log.setAccessibleName("Output of the calculation")
        self.log.setPlaceholderText("The output of the calculation appears here while it runs.")
        lower.addWidget(self.log)
        ow = QWidget()
        ov = QVBoxLayout(ow)
        ov.setContentsMargins(0, 0, 0, 0)
        ov.addWidget(_label("<b>Results</b> — double-click to open", size=9))
        self.outputs = QListWidget()
        self.outputs.setAccessibleName("Result files")
        self.outputs.itemActivated.connect(self._open_output)
        ov.addWidget(self.outputs, 1)
        self.b_plot = QPushButton("Plot Studio"); self.b_plot.clicked.connect(self._plot)
        self.b_res = QPushButton("Open QTAIM results"); self.b_res.clicked.connect(self._results)
        ov.addWidget(self.b_plot)
        ov.addWidget(self.b_res)
        lower.addWidget(ow)
        lower.setSizes([760, 300])
        split.addWidget(lower)
        split.setSizes([580, 240])
        self.stack.addWidget(p1)

    # ------------------------------------------------------------------ cards page
    def _layout_cards(self):
        cols = max(1, min(4, (self.stack.width() - 40) // 290)) if self.stack.width() > 100 else 3
        for key, head, box, grid, cards in self.sections:
            while grid.count():
                grid.takeAt(0)
            vis = [c for c in cards if getattr(c, "match", True)]
            for card in cards:
                card.setVisible(getattr(card, "match", True))
            for i, card in enumerate(vis):
                grid.addWidget(card, i // cols, i % cols)
            for j in range(cols):
                grid.setColumnStretch(j, 1)
        self._cols = cols

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        cols = max(1, min(4, (self.stack.width() - 40) // 290))
        if cols != getattr(self, "_cols", None):
            self._layout_cards()

    def _filter(self):
        t = self.search.text().strip().lower()
        it = self.cats.currentItem()
        cat = it.data(Qt.UserRole) if it else ""
        for key, head, box, grid, cards in self.sections:
            n = 0
            for card in cards:
                c = card.calc
                ok = (not cat or c.category == cat) and (not t or t in (c.title + " " + c.summary + " " +
                                                                         c.program + " " + c.id).lower())
                card.match = ok
                n += ok
            head.setHidden(n == 0)
            box.setHidden(n == 0)
        self._layout_cards()
        self.show_cards()

    def show_cards(self):
        self.stack.setCurrentIndex(0)

    # ------------------------------------------------------------------ form page
    def open_calc(self, calc_id: str):
        calc = K.BY_ID[calc_id]
        if calc.action:
            self.action.emit(calc.action)
            return
        self.calc = calc
        colour = K.CATEGORY[calc.category][3]
        self.f_title.setText(f"<span style='color:{colour}'>●</span> {html.escape(calc.title)}")
        rows = []
        start = K.start_text(calc)
        if start:
            rows.append(f"<b>Starts from:</b> {html.escape(start)}")
        rows.append(f"<b>You give:</b> {html.escape(K.gives_text(calc))}")
        if calc.outputs:
            rows.append(f"<b>You get:</b> {html.escape(calc.outputs)}")
        self.f_summary.setText(html.escape(calc.summary) + "<br>" + "<br>".join(rows))
        host = QWidget()
        hv = QVBoxLayout(host)
        hv.setContentsMargins(0, 0, 8, 0)
        form = QFormLayout()
        hv.addLayout(form)
        hv.addStretch(1)
        form.setLabelAlignment(Qt.AlignRight)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.editors = {}
        fields = list(calc.fields)
        if _is_dialog(calc):
            fields = [K.Field("inputs", "files", "Structures or .gbw files", required=True, filter=K.QTAIM_INPUTS,
                              copy=False),
                      K.Field("basis", "text", "Basis set (structures)", "dyall-v2z",
                              help="Used for structure files; .gbw files carry their own basis.")]
        for f in fields:
            ed = FieldEditor(f)
            ed.changed.connect(self._update_cmd)
            self.editors[f.key] = ed
            if f.kind == "bool":
                form.addRow("", ed)
            else:
                lab = QLabel(f.label + (" *" if f.required else ""))
                lab.setBuddy(ed.w)
                if f.help:
                    lab.setToolTip(f.help)
                form.addRow(lab, ed)
            if f.key == "--charge":
                ed.w.setPlaceholderText("from the file, else 0")
            if f.kind == "file" and f.filter == K.STRUCTURES and self._example_structure(calc):
                b = QPushButton("Use the example molecule")
                b.setToolTip(f"{self._example_structure(calc)} from the worked example of the manual")
                b.clicked.connect(lambda _=False, e=ed: self._use_example_structure(e))
                form.addRow("", b)
        if not fields:
            form.addRow(_label("This calculation needs no input: press Run.", muted=True))
        if _is_dialog(calc):
            preset = ", ".join(f"{k} = {v}" for k, v in calc.dialog.items()) or "the defaults"
            form.addRow(_label(f"Continues in the <b>Run QTAIM</b> dialog with {html.escape(preset)} preset; "
                               "there you can change every engine option. The calculation joins the queue of the "
                               "progress window, and its results open in the 3D viewer.", muted=True))
        form.addRow(_label("* required. Hover over a field for an explanation.", muted=True, size=8))
        self.form_scroll.setWidget(host)
        self.folder.setText(str(self.base / f"{calc.id}-{time.strftime('%Y%m%d-%H%M%S')}"))
        self.extra.clear()
        engine_dialog = _is_dialog(calc)
        self.b_run.setText("Continue in Run QTAIM…" if engine_dialog else "Run")
        self.b_example.setVisible(bool(calc.example) and not engine_dialog)
        self.b_allopts.setEnabled(calc.program in ("catrina-scf",))
        self.more.setVisible(not engine_dialog)
        for w in (self.lower, self.b_stop, self.b_copy, self.b_folder):
            w.setVisible(not engine_dialog)
        self.more.setChecked(False)
        self.b_plot.setVisible(calc.program == "catrina-scf")
        self.b_res.setVisible(calc.program == "catrina-engine")
        self.log.clear()
        self.outputs.clear()
        self._update_cmd()
        self.stack.setCurrentIndex(1)
        first = next(iter(self.editors.values()), None)
        (first.w if first else self.b_run).setFocus()

    def _example_structure(self, calc):
        ex = X.BY_ID.get(calc.example)
        return next((f for f in (ex.files if ex else ()) if f.endswith(K.STRUCT_EXT)), None)

    def _use_example_structure(self, editor):
        name = self._example_structure(self.calc)
        folder = Path(self.folder.text())
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(X.FILES[name])
        editor.set_value(str(folder / name))

    def fill_example(self):
        """Set the form to the worked example of the manual (molecule written into the run folder)."""
        ex = X.BY_ID.get(self.calc.example) if self.calc else None
        if ex is None:
            return
        folder = Path(self.folder.text())
        X.write_inputs(ex, folder)
        args = list(ex.args)
        vals = {}
        keys = {f.key: f for f in self.calc.fields}
        pos = [k for k, f in keys.items() if f.positional]
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("--"):
                f = keys.get(a)
                if f is not None and f.kind == "bool":
                    vals[a] = True
                    i += 1
                    continue
                if f is not None and i + 1 < len(args):
                    vals[a] = args[i + 1]
                i += 2 if (i + 1 < len(args) and not args[i + 1].startswith("--")) else 1
            else:
                if pos:
                    k = pos.pop(0)
                    f = keys[k]
                    if f.kind == "smiles":
                        vals[k] = a.split(":", 1)[1]
                    elif f.kind == "files":
                        vals[k] = [str((folder / a).resolve())]
                    else:
                        vals[k] = str((folder / a).resolve()) if (folder / a).exists() else a
                i += 1
        for k, v in vals.items():
            f = keys[k]
            if f.kind == "int":
                v = int(v)
            elif f.kind == "float":
                v = float(v)
            elif f.kind == "file" and not Path(v).is_absolute():
                v = str((folder / v).resolve())
            self.editors[k].set_value(v)
        known = set(vals)
        rest, i = [], 0
        while i < len(args):
            a = args[i]
            if a.startswith("--") and a not in known and a not in self.calc.fixed:
                rest.append(a)
                if i + 1 < len(args) and not args[i + 1].startswith("--"):
                    rest.append(args[i + 1]); i += 1
            i += 1
        self.extra.setText(" ".join(rest))
        if rest:
            self.more.setChecked(True)
        self.log.appendPlainText(f"Filled with the example '{ex.title}'. Its input files are in {folder}.")

    def values(self) -> dict:
        return {k: e.value() for k, e in self.editors.items()}

    def _update_cmd(self):
        if self.calc is None:
            return
        if _is_dialog(self.calc):
            n = len(self.values().get("inputs", []))
            self.cmd.setText(f"Run QTAIM on {n} file(s) — the dialog shows every option")
            self.problems.setText("")
            self.b_run.setEnabled(True)
            return
        vals = self.values()
        if "--xc" in self.editors and "--method" in self.editors:
            ks = str(vals["--method"]).endswith("ks")
            self.editors["--xc"].setEnabled(ks)
            self.editors["--xc"].w.setToolTip(self.editors["--xc"].f.help if ks else
                                              "Only for Kohn–Sham methods (rks, uks, gks, dks)")
        self.cmd.setText(K.command_line(self.calc, vals, self.extra.text(), folder=self.folder.text()))
        errs = K.validate(self.calc, vals)
        c = theme.colors()
        self.problems.setText(f"<span style='color:{c['warn']}'>To fill in: {html.escape('; '.join(errs))}</span>"
                              if errs else f"<span style='color:{c['success']}'>Ready to run.</span>")
        self.b_run.setEnabled(not errs and self.proc is None)

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Run folder", self.folder.text())
        if d:
            self.folder.setText(d)
            self._update_cmd()

    def _all_options(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(f"All options of {self.calc.program}")
        dlg.resize(900, 600)
        v = QVBoxLayout(dlg)
        v.addWidget(_label("Double-click an option to add it to <i>More options</i>. Options with values get a "
                           "placeholder to edit.", muted=True))
        flt = QLineEdit(); flt.setPlaceholderText("Filter…"); flt.setClearButtonEnabled(True)
        v.addWidget(flt)
        opts = K.scf_option_help()
        t = QTableWidget(len(opts), 3)
        t.setHorizontalHeaderLabels(["Option", "Values", "What it does"])
        t.verticalHeader().hide()
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        for r, (k, d) in enumerate(sorted(opts.items())):
            t.setItem(r, 0, QTableWidgetItem(k))
            t.setItem(r, 1, QTableWidgetItem("(switch)" if d["flag"] else " | ".join(x or "''" for x in d["choices"])
                                             or "value"))
            t.setItem(r, 2, QTableWidgetItem(d["help"]))
        t.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        t.resizeColumnsToContents()
        v.addWidget(t, 1)

        def filt(s):
            s = s.lower()
            for r in range(t.rowCount()):
                t.setRowHidden(r, s not in (t.item(r, 0).text() + t.item(r, 2).text()).lower())

        def add(r, _c):
            k = t.item(r, 0).text()
            d = opts[k]
            val = "" if d["flag"] else (" " + (d["choices"][0] if d["choices"] and d["choices"][0] else "VALUE"))
            self.extra.setText((self.extra.text() + " " + k + val).strip())
            self.more.setChecked(True)

        flt.textChanged.connect(filt)
        t.cellDoubleClicked.connect(add)
        b = QPushButton("Close"); b.clicked.connect(dlg.accept)
        v.addWidget(b, 0, Qt.AlignRight)
        dlg.exec()

    # ------------------------------------------------------------------ running
    def argv(self) -> list[str]:
        return [sys.executable, "-m", MODULE[self.calc.program]] + K.build_argv(
            self.calc, self.values(), self.extra.text(), folder=self.folder.text())

    def run(self):
        if self.calc is None or self.proc is not None:
            return
        vals = self.values()
        if _is_dialog(self.calc):
            preset = dict(self.calc.dialog)
            if vals.get("basis"):
                preset["basis"] = vals["basis"]
            self.run_qtaim.emit(list(vals.get("inputs", [])), preset)
            return
        errs = K.validate(self.calc, vals)
        if errs:
            self.log.appendPlainText("Cannot run yet: " + "; ".join(errs))
            return
        folder = Path(self.folder.text()).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        for src in K.inputs_to_copy(self.calc, vals):
            dest = folder / src.name
            if src.resolve() != dest.resolve():
                shutil.copy(src, dest)
        argv = self.argv()
        self.log.clear()
        self.outputs.clear()
        self.log.appendPlainText(f"$ {self.cmd.text()}\n(in {folder})\n")
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        pkg = str(Path(K.__file__).resolve().parents[1])
        sep = ";" if sys.platform == "win32" else ":"
        env.insert("PYTHONPATH", pkg + ((sep + env.value("PYTHONPATH")) if env.contains("PYTHONPATH") else ""))
        env.insert("MPLBACKEND", "Agg")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(folder))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.t0 = time.time()
        self.proc.start(argv[0], argv[1:])
        self.b_run.setEnabled(False)
        self.b_stop.setEnabled(True)

    def _read(self):
        text = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").replace("\r\n", "\n")
        cur = self.log.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        cur.insertText(text)
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()

    def _done(self, code, _status):
        dt = time.time() - getattr(self, "t0", time.time())
        ok = code == 0
        self.log.appendPlainText(f"\n{'✔ finished' if ok else '✘ failed'} (return code {code}) in {dt:.1f} s. "
                                 f"Files are in {self.folder.text()}.")
        try:   # the ORCA-style output files of this run (.log with everything, .err when something went wrong)
            t0 = getattr(self, "t0", 0) - 1
            new = [p for p in Path(self.folder.text()).iterdir()
                   if p.suffix in (".log", ".err", ".bibtex") and p.stat().st_mtime >= t0]
            for p in sorted(new, key=lambda p: (p.suffix != ".err", p.name)):
                what = {".log": "output of the calculation (double-click it in the list to open it)",
                        ".err": "what went wrong and what to try",
                        ".bibtex": "papers to cite for this calculation"}[p.suffix]
                self.log.appendPlainText(f"  {p.name}: {what}")
        except Exception:
            pass
        self.proc = None
        self.b_stop.setEnabled(False)
        self._list_outputs()
        self._update_cmd()

    def stop(self):
        if self.proc is not None:
            self.proc.kill()

    def _list_outputs(self):
        self.outputs.clear()
        folder = Path(self.folder.text())
        if not folder.is_dir():
            return
        for p in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.suffix, p.name)):
            it = QListWidgetItem(("📁 " if p.is_dir() else "") + p.name)
            it.setData(Qt.UserRole, str(p))
            self.outputs.addItem(it)

    def _open_output(self, it):
        p = Path(it.data(Qt.UserRole))
        if p.name.endswith("_scf.json"):
            self.plot_results.emit(str(p))
        elif p.is_dir() and "_artifacts" in p.name:
            self.open_results.emit(str(p))
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _plot(self):
        js = sorted(Path(self.folder.text()).glob("*_scf.json"))
        if js:
            self.plot_results.emit(str(js[0]))
        else:
            self.log.appendPlainText("No catrina-scf result in the run folder yet.")

    def _results(self):
        arts = sorted(Path(self.folder.text()).glob("*_artifacts"))
        if arts:
            self.open_results.emit(str(arts[0]))
        else:
            self.log.appendPlainText("No QTAIM results in the run folder yet.")
