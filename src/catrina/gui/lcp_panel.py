"""Atomic Laplacian critical points: where each atom concentrates and where it depletes charge.

The checked atoms are the ones that are searched and the ones that are shown (in the table and in
the 3D view): tick one atom, two, three or all of them."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from catrina import helptext
from catrina.gui import theme

TYPE_ORDER = ["CC", "saddle(3,+1)", "saddle(3,-1)", "CD", "CC ring", "CD ring", "saddle ring"]


def legend_html() -> str:
    c = theme.LCP_COLORS
    return (
        "<b>Colour code</b> — critical points of L = −∇²ρ in the valence shell "
        "(Bader 1990; Bader, MacDougall &amp; Lau 1984):<br>"
        f"<span style='color:{c['CC']}'>●</span> <b>CC (3,−3)</b>: charge concentration. <i>Bonded</i> CCs point to "
        "a bonded atom; <i>nonbonded</i> CCs are the lone pairs (Lewis base sites).<br>"
        f"<span style='color:{c['saddle(3,+1)']}'>●</span> <b>hole (3,+1)</b>: charge depletion on the valence shell, "
        "where nucleophiles attack (Lewis acid sites).<br>"
        f"<span style='color:{c['saddle(3,-1)']}'>●</span> <b>saddle (3,−1)</b>: joins two concentrations.<br>"
        f"<span style='color:{c['CD']}'>●</span> <b>minimum (3,+3)</b>: strongest local depletion, just outside "
        "the valence shell.<br>"
        f"<span style='color:{c['CC']}'>◯</span><span style='color:{c['CD']}'>◯</span>"
        f"<span style='color:{c['saddle ring']}'>◯</span> rings (linear molecules): the point is a whole circle "
        "around the axis; drawn and listed once.")


class LaplacianCPPanel(QWidget):
    show_cps = Signal(object)          # dict label -> atom record (all computed atoms)
    filter_changed = Signal(object)    # set of atom labels to show
    pick = Signal(str)                 # LCP id clicked in the table
    status = Signal(str)

    def __init__(self, call, parent=None):
        super().__init__(parent)
        self.call = call               # MainWindow.call(route, payload, done, fail, what)
        self.results = None
        self.data: dict = {}
        lv = QVBoxLayout(self)
        lv.setContentsMargins(6, 6, 6, 6)
        intro = QLabel("Where does each atom <b>concentrate</b> its electrons (bonds, lone pairs) and where is it "
                       "<b>depleted</b> (holes where nucleophiles attack)? Tick the atoms, press <b>Find</b>; "
                       "the ticked atoms are also the ones shown.")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        lv.addWidget(intro)
        g = QGroupBox("Atoms")
        gv = QVBoxLayout(g)
        self.atoms = QListWidget()
        self.atoms.setSelectionMode(QAbstractItemView.NoSelection)
        self.atoms.setMaximumHeight(160)
        self.atoms.itemChanged.connect(self._atoms_changed)
        gv.addWidget(self.atoms)
        hb = QHBoxLayout()
        for lab, fn in (("All", lambda: self._check(lambda s: True)), ("None", lambda: self._check(lambda s: False)),
                        ("Heavy atoms", lambda: self._check(lambda s: s != "H"))):
            b = QPushButton(lab); b.clicked.connect(fn); hb.addWidget(b)
        gv.addLayout(hb)
        self.core = QCheckBox("Also search the inner (core) shells")
        self.core.setToolTip("Normally only the valence shell is searched; the inner shells are spherical and "
                             "chemically inert.")
        gv.addWidget(self.core)
        self.compute_btn = QPushButton("Find Laplacian critical points of the ticked atoms")
        self.compute_btn.setProperty("role", "primary")
        self.compute_btn.clicked.connect(self.compute)
        gv.addWidget(self.compute_btn)
        lv.addWidget(g)
        legend = QLabel(legend_html())
        legend.setWordWrap(True)
        legend.setTextFormat(Qt.RichText)
        legend.setToolTip(helptext.html("neg_laplacian"))
        lv.addWidget(legend)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Atom", "Type", "Bonding", "r (bohr)", "L (au)", "∇²ρ (e Å⁻⁵)", "Id"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.cellClicked.connect(lambda r, c: self.table.item(r, 6) and self.pick.emit(self.table.item(r, 6).text()))
        self.table.setToolTip("Click a row to select the point in the 3D view.")
        lv.addWidget(self.table, 1)
        self.info = QLabel("")
        self.info.setProperty("role", "hint")
        self.info.setWordWrap(True)
        lv.addWidget(self.info)

    # ------------------------------------------------------------------
    def set_results(self, results):
        self.results = results
        self.data = dict(results.laplacian_cps or {})
        self.atoms.blockSignals(True)
        self.atoms.clear()
        for n in results.nodes:
            if n.get("element") == "NNA":
                continue
            lab = n.get("label", "")
            it = QListWidgetItem(lab + (f"  ({len(self.data[lab].get('cps', []))} found)" if lab in self.data else ""))
            it.setData(Qt.UserRole, lab)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            on = lab in self.data if self.data else n.get("element") != "H"
            it.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.atoms.addItem(it)
        self.atoms.blockSignals(False)
        self._fill()
        self.filter_changed.emit(set(self.selected_atoms()))

    def _check(self, pred):
        self.atoms.blockSignals(True)
        for i in range(self.atoms.count()):
            it = self.atoms.item(i)
            sym = it.data(Qt.UserRole).rstrip("0123456789")
            it.setCheckState(Qt.Checked if pred(sym) else Qt.Unchecked)
        self.atoms.blockSignals(False)
        self._atoms_changed()

    def _atoms_changed(self, *a):
        self._fill()
        self.filter_changed.emit(set(self.selected_atoms()))

    def selected_atoms(self):
        return [self.atoms.item(i).data(Qt.UserRole) for i in range(self.atoms.count())
                if self.atoms.item(i).checkState() == Qt.Checked]

    def compute(self):
        if self.results is None:
            QMessageBox.information(self, "Laplacian critical points", "Open a result first (File ▸ Open results).")
            return
        atoms = self.selected_atoms()
        if not atoms:
            QMessageBox.information(self, "Laplacian critical points", "Tick at least one atom.")
            return
        self.compute_btn.setEnabled(False)
        self.info.setText(f"Searching {len(atoms)} atom(s)… (a few seconds per atom)")
        self.call("/api/laplacian_cps", {"atoms": atoms, "include_core": self.core.isChecked()},
                  self._got, self._failed, "Laplacian critical points")

    def _got(self, res):
        self.compute_btn.setEnabled(True)
        self.data.update(res.get("atoms", {}))
        self.atoms.blockSignals(True)
        for i in range(self.atoms.count()):
            it = self.atoms.item(i)
            lab = it.data(Qt.UserRole)
            if lab in self.data:
                it.setText(f"{lab}  ({len(self.data[lab].get('cps', []))} found)")
        self.atoms.blockSignals(False)
        self._fill()
        self.show_cps.emit(self.data)
        self.filter_changed.emit(set(self.selected_atoms()))
        n = sum(len(a.get("cps", [])) for a in res.get("atoms", {}).values())
        self.info.setText(f"{n} critical points of L found; saved in laplacian_cps/laplacian_cps.json")
        self.status.emit("Laplacian critical points updated")

    def _failed(self, msg):
        self.compute_btn.setEnabled(True)
        self.info.setText("")
        QMessageBox.warning(self, "Laplacian critical points", f"The search failed:\n{msg}")

    def _fill(self):
        shown = set(self.selected_atoms())
        rows = [(lab, c) for lab, a in (self.data or {}).items() if lab in shown for c in a.get("cps", [])]
        rows.sort(key=lambda t: (t[0], TYPE_ORDER.index(t[1]["type"]) if t[1]["type"] in TYPE_ORDER else 9,
                                 t[1].get("r_bohr", 0)))
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for i, (lab, c) in enumerate(rows):
            t = c.get("type", "")
            vals = [lab, theme.LCP_SHORT.get(t, t), c.get("bonding") or "", f"{c.get('r_bohr', 0):.4f}",
                    f"{c.get('L_au', 0):.5g}", f"{-c.get('L_e_per_A5', 0):.4g}", c.get("id", "")]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j == 1:
                    it.setForeground(QColor(theme.LCP_COLORS.get(t, "#AAAAAA")))
                    it.setToolTip(helptext.html(theme.LCP_HELP.get(t, "")))
                if j in (3, 4, 5):
                    try:
                        it.setData(Qt.EditRole, float(v))
                    except ValueError:
                        pass
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)
        if not rows and self.data:
            self.info.setText("Tick the atoms whose Laplacian critical points you want to see.")
