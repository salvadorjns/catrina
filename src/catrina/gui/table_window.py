"""Tables: choose atoms, critical points, Laplacian critical points, critical rings or atom pairs,
choose the properties, and get a table to copy (Excel, Word, LibreOffice) or to save as CSV, LaTeX
or Markdown.

Every property comes from catrina.catalog, which also gives its unit, its LaTeX header and its
explanation (hover a property or a column header)."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from catrina import catalog as C
from catrina import helptext

SHORT = {"atoms": "Atoms", "cps": "CPs of ρ", "lcps": "Laplacian CPs", "rings": "Rings", "pairs": "Pairs"}
FORMATS = [("Fixed decimals", "fixed"), ("Significant digits", "significant"), ("Scientific", "scientific")]


class _NumItem(QTableWidgetItem):
    """Sorts by number, not by text."""

    def __init__(self, text, value):
        super().__init__(text)
        self.v = value

    def __lt__(self, other):
        a, b = self.v, getattr(other, "v", None)
        if isinstance(a, float) and isinstance(b, float):
            return a < b
        if isinstance(a, float):
            return True
        if isinstance(b, float):
            return False
        return str(a or "") < str(b or "")


class TableWindow(QDialog):
    pick_in_view = Signal(str, str)      # kind of the 3D object, its label

    def __init__(self, lcp_getter=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tables — CATRINA")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1320, 860)
        self.results = None
        self.lcp_getter = lcp_getter or (lambda: None)
        self.objs: dict[str, list[C.Obj]] = {k: [] for k in C.PROPS}
        self.tables: list[tuple[C.Table, QTableWidget]] = []

        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("<b>1.</b> Tick the atoms, critical points, Laplacian critical points, rings or atom pairs. "
                       "<b>2.</b> Tick the properties (hover one for its definition). <b>3.</b> Press "
                       "<b>Make tables</b>. Copy them into Excel, Word or LibreOffice, or save them as CSV, LaTeX "
                       "or Markdown.")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        v.addWidget(intro)

        top = QSplitter(Qt.Horizontal)
        # ---------------------------------------------------------------- objects
        g1 = QGroupBox("1. What to tabulate")
        g1v = QVBoxLayout(g1)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.itemChanged.connect(self._tree_changed)
        g1v.addWidget(self.tree, 1)
        h = QHBoxLayout()
        for text, fn in (("All", lambda: self._check_all(True)), ("None", lambda: self._check_all(False))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b)
        self.pick = QCheckBox("Add by clicking in the 3D view")
        self.pick.setToolTip("While this is ticked, every atom or critical point you click in the 3D viewer is "
                             "ticked (or unticked) here.")
        h.addWidget(self.pick)
        h.addStretch(1)
        g1v.addLayout(h)
        top.addWidget(g1)
        # ---------------------------------------------------------------- properties
        g2 = QGroupBox("2. Which properties")
        g2v = QVBoxLayout(g2)
        self.prop_tabs = QTabWidget()
        self.prop_lists: dict[str, QListWidget] = {}
        for kind, plist in C.PROPS.items():
            lw = QListWidget()
            lw.setSelectionMode(QAbstractItemView.NoSelection)
            for p in plist:
                ut = (" | ".join(n for n, _f, _t in C.UNIT_CHOICES[p.unit]) if p.unit in C.UNIT_CHOICES else p.unit)
                it = QListWidgetItem(p.label + (f"   [{ut}]" if p.unit and not p.text else ""))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if p.default else Qt.Unchecked)
                it.setData(Qt.UserRole, p.key)
                if p.help:
                    it.setToolTip(helptext.html(p.help))
                lw.addItem(it)
            lw.currentItemChanged.connect(lambda cur, _prev: self._prop_help(cur))
            lw.itemEntered.connect(self._prop_help)
            lw.setMouseTracking(True)
            self.prop_lists[kind] = lw
            self.prop_tabs.addTab(lw, SHORT[kind])
            self.prop_tabs.setTabToolTip(self.prop_tabs.count() - 1, C.KINDS[kind])
        g2v.addWidget(self.prop_tabs, 1)
        h = QHBoxLayout()
        for text, fn in (("Defaults", lambda: self._props_set("default")), ("All", lambda: self._props_set("all")),
                         ("None", lambda: self._props_set("none"))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch(1)
        g2v.addLayout(h)
        self.prop_info = QLabel("")
        self.prop_info.setWordWrap(True)
        self.prop_info.setTextFormat(Qt.RichText)
        self.prop_info.setProperty("role", "hint")
        self.prop_info.setMinimumHeight(56)
        g2v.addWidget(self.prop_info)
        top.addWidget(g2)
        # ---------------------------------------------------------------- units and format
        g3 = QGroupBox("Units and numbers")
        f = QFormLayout(g3)
        self.unit_box = {}
        for key, title in (("length", "Lengths"), ("volume", "Volumes"), ("energy", "Atomic energies"),
                           ("dipole", "Dipoles")):
            cb = QComboBox()
            for name, _f, _t in C.UNIT_CHOICES[key]:
                cb.addItem(name)
            self.unit_box[key] = cb
            f.addRow(title, cb)
        self.unit_box["length"].setCurrentIndex(1)     # Å, as chemists read distances
        self.fmt = QComboBox()
        for name, _k in FORMATS:
            self.fmt.addItem(name)
        f.addRow("Numbers", self.fmt)
        self.digits = QSpinBox()
        self.digits.setRange(1, 15)
        self.digits.setValue(6)
        f.addRow("Digits", self.digits)
        self.transpose = QCheckBox("Properties as rows")
        f.addRow("", self.transpose)
        note = QLabel("Point values are in atomic units. CSV files keep full precision.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        f.addRow(note)
        self.make_btn = QPushButton("Make tables")
        self.make_btn.setProperty("role", "primary")
        self.make_btn.clicked.connect(self.make)
        f.addRow(self.make_btn)
        top.addWidget(g3)
        top.setSizes([400, 520, 300])
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(top)
        # ---------------------------------------------------------------- tables
        self.out_tabs = QTabWidget()
        vsplit.addWidget(self.out_tabs)
        vsplit.setSizes([440, 380])
        vsplit.setChildrenCollapsible(False)
        v.addWidget(vsplit, 1)
        h = QHBoxLayout()
        self.btn_copy = QPushButton("Copy (Excel / Word)")
        self.btn_copy.setToolTip("Copies the table (or the selected cells) as tab-separated text and as an HTML "
                                 "table: paste it into Excel, LibreOffice or Word.")
        self.btn_copy.clicked.connect(self.copy)
        self.btn_copytex = QPushButton("Copy LaTeX")
        self.btn_copytex.clicked.connect(lambda: self._copy_text("latex"))
        self.btn_csv = QPushButton("Save CSV…")
        self.btn_csv.clicked.connect(lambda: self.save("csv"))
        self.btn_tex = QPushButton("Save LaTeX…")
        self.btn_tex.clicked.connect(lambda: self.save("tex"))
        self.btn_md = QPushButton("Save Markdown…")
        self.btn_md.clicked.connect(lambda: self.save("md"))
        self.btn_all = QPushButton("Save all tables (CSV)…")
        self.btn_all.clicked.connect(self.save_all)
        for b in (self.btn_copy, self.btn_copytex, self.btn_csv, self.btn_tex, self.btn_md, self.btn_all):
            b.setEnabled(False)
            h.addWidget(b)
        h.addStretch(1)
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        h.addWidget(self.status)
        v.addLayout(h)
        QShortcut(QKeySequence.Copy, self, activated=self.copy)

    # ------------------------------------------------------------------ objects
    def set_results(self, results):
        self.results = results
        self.refresh_objects()
        self.out_tabs.clear()
        self.tables = []
        self._buttons()

    def refresh_objects(self):
        """Fill the object tree (keeps what was ticked when called again, e.g. after new LCPs)."""
        ticked = self.checked() if self.tree.topLevelItemCount() else None
        if self.results is None:
            self.tree.clear()
            return
        lcps = {}
        lcps.update(getattr(self.results, "laplacian_cps", {}) or {})
        lcps.update(self.lcp_getter() or {})
        self.objs = C.collect(self.results, lcps)
        self.tree.blockSignals(True)
        self.tree.clear()
        for kind, lst in self.objs.items():
            if not lst:
                if kind == "lcps":
                    it = QTreeWidgetItem([f"{C.KINDS[kind]} — none yet (Tools ▸ Atomic Laplacian critical points)"])
                    it.setDisabled(True)
                    self.tree.addTopLevelItem(it)
                continue
            top = QTreeWidgetItem([f"{C.KINDS[kind]}  ({len(lst)})"])
            top.setFlags(top.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            top.setCheckState(0, Qt.Unchecked)
            self.tree.addTopLevelItem(top)
            groups = {}
            for o in lst:
                parent = top
                if kind in ("cps", "lcps") or (kind == "atoms" and o.group != "Atoms"):
                    if o.group not in groups:
                        g = QTreeWidgetItem([o.group])
                        g.setFlags(g.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
                        g.setCheckState(0, Qt.Unchecked)
                        top.addChild(g)
                        groups[o.group] = g
                    parent = groups[o.group]
                it = QTreeWidgetItem([self._obj_text(o)])
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setData(0, Qt.UserRole, (kind, o.oid))
                parent.addChild(it)
                on = (ticked is not None and (kind, o.oid) in ticked) or (ticked is None and kind == "atoms")
                it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
            top.setExpanded(kind in ("atoms", "cps"))
        self.tree.blockSignals(False)

    @staticmethod
    def _obj_text(o: C.Obj) -> str:
        r = o.rec
        if o.kind == "atoms":
            q = r.get("charge_e")
            return f"{o.oid}" + (f"    q = {q:+.4f} e" if isinstance(q, float) else "")
        if o.kind == "cps":
            extra = r.get("atoms_text") or ""
            rho = r.get("rho")
            return f"{o.oid}  {extra}" + (f"    ρ = {rho:.4f}" if isinstance(rho, float) else "")
        if o.kind == "lcps":
            b = r.get("bonding")
            return f"{o.oid}" + (f"  ({b})" if b and b != "—" else "") + \
                (f"    r = {float(r.get('r_bohr', 0)) * C.BOHR_A:.3f} Å" if r.get("r_bohr") is not None else "")
        if o.kind == "pairs":
            di = r.get("DI")
            return f"{o.oid}" + (f"    δ = {float(di):.4f}" if di not in (None, "") else "") + \
                ("   (bonded)" if r.get("bonded") == "yes" else "")
        return o.oid

    def _items(self):
        out = []

        def walk(it):
            if it.data(0, Qt.UserRole):
                out.append(it)
            for i in range(it.childCount()):
                walk(it.child(i))
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))
        return out

    def checked(self) -> set:
        return {tuple(it.data(0, Qt.UserRole)) for it in self._items() if it.checkState(0) == Qt.Checked}

    def _check_all(self, on: bool):
        for i in range(self.tree.topLevelItemCount()):
            t = self.tree.topLevelItem(i)
            if t.flags() & Qt.ItemIsUserCheckable:
                t.setCheckState(0, Qt.Checked if on else Qt.Unchecked)

    def _tree_changed(self, it, _col):
        d = it.data(0, Qt.UserRole)
        if d:
            kind = d[0]
            i = list(C.PROPS).index(kind)
            self.prop_tabs.setCurrentIndex(i)

    def toggle_from_view(self, o):
        """A click in the 3D view while 'Add by clicking' is ticked."""
        if not self.pick.isChecked() or o is None:
            return
        kind = {"atom": "atoms", "NNA": "atoms", "BCP": "cps", "RCP": "cps", "CCP": "cps",
                "laplacian_cp": "lcps", "ring": "rings"}.get(o.get("kind"))
        if kind is None:
            return
        for it in self._items():
            if tuple(it.data(0, Qt.UserRole)) == (kind, o.get("label")):
                it.setCheckState(0, Qt.Unchecked if it.checkState(0) == Qt.Checked else Qt.Checked)
                p = it.parent()
                while p is not None:
                    p.setExpanded(True)
                    p = p.parent()
                self.tree.scrollToItem(it)
                self.status.setText(f"{o.get('label')} {'added' if it.checkState(0) == Qt.Checked else 'removed'}")
                return

    # ------------------------------------------------------------------ properties
    def _prop_help(self, it):
        if it is None:
            return
        kind = list(C.PROPS)[self.prop_tabs.currentIndex()]
        p = {q.key: q for q in C.PROPS[kind]}.get(it.data(Qt.UserRole))
        self.prop_info.setText(helptext.html(p.help) if p is not None and p.help else "")

    def _props_set(self, how):
        kind = list(C.PROPS)[self.prop_tabs.currentIndex()]
        lw = self.prop_lists[kind]
        defaults = {p.key for p in C.PROPS[kind] if p.default}
        for i in range(lw.count()):
            it = lw.item(i)
            on = how == "all" or (how == "default" and it.data(Qt.UserRole) in defaults)
            it.setCheckState(Qt.Checked if on else Qt.Unchecked)

    def selected_props(self, kind) -> list[str]:
        lw = self.prop_lists[kind]
        return [lw.item(i).data(Qt.UserRole) for i in range(lw.count()) if lw.item(i).checkState() == Qt.Checked]

    def units(self) -> dict:
        return {k: cb.currentIndex() for k, cb in self.unit_box.items()}

    def number_format(self):
        return FORMATS[self.fmt.currentIndex()][1], self.digits.value()

    # ------------------------------------------------------------------ tables
    def make(self):
        if self.results is None:
            QMessageBox.information(self, "Tables", "Open a result first (File ▸ Open results).")
            return
        chosen = self.checked()
        self.out_tabs.clear()
        self.tables = []
        mode, digits = self.number_format()
        empty_props = []
        for kind, lst in self.objs.items():
            objs = [o for o in lst if (kind, o.oid) in chosen]
            if not objs:
                continue
            keys = self.selected_props(kind)
            if not keys:
                empty_props.append(C.KINDS[kind])
                continue
            t = C.build(kind, objs, keys, self.units())
            w = self._widget(t, mode, digits)
            self.tables.append((t, w))
            self.out_tabs.addTab(w, f"{C.KINDS[kind]} ({len(objs)})")
        self._buttons()
        if not self.tables:
            msg = "Tick at least one object and one property."
            if empty_props:
                msg = "No property is ticked for: " + ", ".join(empty_props)
            self.status.setText(msg)
            return
        self.status.setText(f"{len(self.tables)} table(s) made" +
                            (f"; no property ticked for {', '.join(empty_props)}" if empty_props else ""))

    def _widget(self, t: C.Table, mode, digits) -> QTableWidget:
        tr = self.transpose.isChecked()
        hdr = t.header()
        nr, nc = (len(t.columns), len(t.rows)) if tr else (len(t.rows), len(t.columns))
        w = QTableWidget(nr, nc)
        w.setEditTriggers(QAbstractItemView.NoEditTriggers)
        w.setSelectionMode(QAbstractItemView.ExtendedSelection)
        w.setAlternatingRowColors(True)
        first = [C.fmt(r[0], mode, digits) for r in t.rows]
        if tr:
            w.setHorizontalHeaderLabels(first)
            w.setVerticalHeaderLabels(hdr)
        else:
            w.setHorizontalHeaderLabels(hdr)
            w.verticalHeader().setVisible(False)
        for j, (p, _u, _x) in enumerate(t.columns):
            hi = w.verticalHeaderItem(j) if tr else w.horizontalHeaderItem(j)
            if hi is not None and p.help:
                hi.setToolTip(helptext.html(p.help))
        for i, r in enumerate(t.rows):
            for j, val in enumerate(r):
                it = _NumItem(C.fmt(val, mode, digits), val)
                if isinstance(val, float):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    it.setToolTip(repr(val))
                if tr:
                    w.setItem(j, i, it)
                else:
                    w.setItem(i, j, it)
        w.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)   # keep the catalogue order until a click
        w.setSortingEnabled(not tr)
        w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        w.setProperty("transposed", tr)
        return w

    def current(self):
        i = self.out_tabs.currentIndex()
        return self.tables[i] if 0 <= i < len(self.tables) else (None, None)

    def _buttons(self):
        on = bool(self.tables)
        for b in (self.btn_copy, self.btn_copytex, self.btn_csv, self.btn_tex, self.btn_md, self.btn_all):
            b.setEnabled(on)

    def _visible_grid(self, w: QTableWidget, only_selection: bool):
        """The table as shown (sorted, possibly transposed), as a list of rows of strings, with headers."""
        rows_idx = range(w.rowCount())
        cols_idx = range(w.columnCount())
        sel = w.selectedRanges() if only_selection else []
        if sel:
            rs = sorted({r for s in sel for r in range(s.topRow(), s.bottomRow() + 1)})
            cs = sorted({c for s in sel for c in range(s.leftColumn(), s.rightColumn() + 1)})
            if len(rs) * len(cs) > 1:
                rows_idx, cols_idx = rs, cs
        tr = bool(w.property("transposed"))
        head = ([""] if tr else []) + [w.horizontalHeaderItem(c).text() for c in cols_idx]
        out = [head]
        for r in rows_idx:
            line = [w.verticalHeaderItem(r).text()] if tr else []
            line += [(w.item(r, c).text() if w.item(r, c) else "") for c in cols_idx]
            out.append(line)
        return out

    def copy(self):
        _t, w = self.current()
        if w is None:
            return
        grid = self._visible_grid(w, True)
        tsv = "\n".join("\t".join(x) for x in grid) + "\n"
        from html import escape
        html = ("<table border='1' cellspacing='0' cellpadding='3'><tr>" +
                "".join(f"<th>{escape(x)}</th>" for x in grid[0]) + "</tr>" +
                "".join("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in r) + "</tr>" for r in grid[1:]) +
                "</table>")
        md = QMimeData()
        md.setText(tsv)
        md.setHtml(html)
        QGuiApplication.clipboard().setMimeData(md)
        self.status.setText(f"Copied {len(grid) - 1} row(s): paste into Excel, LibreOffice or Word")

    def _text(self, fmt: str, t: C.Table) -> str:
        mode, digits = self.number_format()
        name = getattr(self.results, "name", "")
        if fmt == "latex" or fmt == "tex":
            return C.to_latex(t, mode, digits, caption=f"{C.KINDS[t.kind]} of {name} (CATRINA)",
                              label=f"tab:{name}_{t.kind}")
        if fmt == "md":
            return C.to_markdown(t, mode, digits)
        return C.to_csv(t)

    def _copy_text(self, fmt):
        t, _w = self.current()
        if t is None:
            return
        QGuiApplication.clipboard().setText(self._text(fmt, t))
        self.status.setText("LaTeX table copied (needs \\usepackage{booktabs})")

    def _folder(self) -> Path:
        try:
            d = Path(self.results.state_dir).parent / "tables"
            d.mkdir(parents=True, exist_ok=True)
            return d
        except Exception:
            return Path.home()

    def save(self, fmt):
        t, _w = self.current()
        if t is None:
            return
        ext = {"csv": "csv", "tex": "tex", "md": "md"}[fmt]
        filt = {"csv": "CSV (*.csv)", "tex": "LaTeX (*.tex)", "md": "Markdown (*.md)"}[fmt]
        name = f"{self.results.name}_{t.kind}_{time.strftime('%Y%m%d_%H%M%S')}.{ext}"
        fn, _ = QFileDialog.getSaveFileName(self, "Save the table", str(self._folder() / name), filt)
        if not fn:
            return
        try:
            Path(fn).write_text(self._text(fmt, t), encoding="utf-8", newline="")
        except OSError as exc:
            QMessageBox.warning(self, "Save", f"Could not write {fn}:\n{exc}")
            return
        self.status.setText(f"Saved {fn}")

    def save_all(self):
        if not self.tables:
            return
        d = QFileDialog.getExistingDirectory(self, "Folder for the CSV files", str(self._folder()))
        if not d:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        n = 0
        for t, _w in self.tables:
            p = Path(d) / f"{self.results.name}_{t.kind}_{stamp}.csv"
            try:
                p.write_text(C.to_csv(t), encoding="utf-8", newline="")
                n += 1
            except OSError as exc:
                QMessageBox.warning(self, "Save", f"Could not write {p}:\n{exc}")
        self.status.setText(f"{n} CSV file(s) saved in {d}")
