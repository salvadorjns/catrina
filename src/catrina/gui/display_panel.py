"""What the 3D view shows: a tree of the layers that exist for this molecule, each with a check
box, plus the Appearance window (sizes, background, axes)."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap, QPainter, QBrush
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton,
                               QSlider, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from catrina import helptext
from catrina.gui import theme
from catrina.gui.canvas3d import CPCOL

CP_TITLES = {"BCP": "Bond critical points (3,−1)", "RCP": "Ring critical points (3,+1)",
             "CCP": "Cage critical points (3,+3)"}


def _dot(color: str, ring=False) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    if ring:
        p.setPen(QColor(color)); p.setBrush(Qt.NoBrush)
        p.drawEllipse(2, 2, 10, 10)
    else:
        p.setPen(Qt.NoPen); p.setBrush(QBrush(QColor(color)))
        p.drawEllipse(2, 2, 10, 10)
    p.end()
    return QIcon(pm)


class DisplayPanel(QWidget):
    save_image = Signal()

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        hint = QLabel("Tick what to show. Expand a group (▸) to choose single atoms or critical points. "
                      "Hover over an item for an explanation.")
        hint.setWordWrap(True); hint.setProperty("role", "hint")
        v.addWidget(hint)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.itemChanged.connect(self._changed)
        v.addWidget(self.tree, 1)
        h = QHBoxLayout()
        for lab, which, tip in (("x", "x", "Look along x"), ("y", "y", "Look along y"), ("z", "z", "Look along z"),
                                ("3D", "iso", "Isometric view"), ("Reset", "reset", "Initial view (R)")):
            b = QPushButton(lab); b.setToolTip(tip)
            b.clicked.connect(lambda _=False, w_=which: self.view.set_view(w_))
            h.addWidget(b)
        v.addLayout(h)
        sb = QPushButton("Save image (high resolution, images/)")
        sb.clicked.connect(self.save_image)
        v.addWidget(sb)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setProperty("role", "hint")
        v.addWidget(self.summary)
        self._building = False
        view.contents_changed.connect(self.rebuild)

    # ------------------------------------------------------------------
    def _item(self, parent, text, key=None, checked=True, help_key=None, icon=None, data=None):
        it = QTreeWidgetItem(parent, [text])
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
        it.setData(0, Qt.UserRole, (key, data))
        if help_key:
            it.setToolTip(0, helptext.html(help_key))
        if icon is not None:
            it.setIcon(0, icon)
        return it

    def _group(self, text, help_key=None):
        it = QTreeWidgetItem(self.tree, [text])
        f = it.font(0); f.setBold(True); it.setFont(0, f)
        it.setFlags(it.flags() & ~Qt.ItemIsUserCheckable)
        if help_key:
            it.setToolTip(0, helptext.html(help_key))
        it.setExpanded(True)
        return it

    def rebuild(self):
        vw = self.view
        self._building = True
        self.tree.clear()
        if not vw.nodes:
            self._building = False
            return
        S = vw.show
        g = self._group("Molecule")
        real = [n for n in vw.nodes if not n["nna"]]
        at = self._item(g, f"Atoms ({len(real)})", "show:atoms", S["atoms"])
        for n in real:
            self._item(at, n["label"], "atom", n["label"] not in vw.hidden_atoms, icon=_dot(n["color"]), data=n["label"])
        self._item(g, "Atom labels", "show:labels", S["labels"])
        if vw.paths:
            self._item(g, f"Bond paths ({len(vw.paths)})", "show:bond_paths", S["bond_paths"], "bond_path")
        g2 = self._group("Critical points of ρ", "poincare_hopf")
        for t in ("BCP", "RCP", "CCP"):
            lst = [c for c in vw.cps if c["type"] == t]
            if not lst:
                continue
            it = self._item(g2, f"{CP_TITLES[t]} ({len(lst)})", f"show:{t}", S[t], t, _dot(CPCOL[t]))
            for c in lst:
                bond = c["data"].get("bond") or ""
                self._item(it, f"{c['id']}  {bond}", "cp", c["id"] not in vw.hidden_cps, t, data=c["id"])
            it.setExpanded(False)
        nna = [n for n in vw.nodes if n["nna"]]
        if nna:
            self._item(g2, f"Non-nuclear attractors ({len(nna)})", "show:NNA", S["NNA"], "NNA", _dot(CPCOL["NNA"]))
        if vw.rings:
            self._item(g2, f"Critical rings ({len(vw.rings)})", "show:rings", S["rings"], "critical_ring",
                       _dot(CPCOL["BCP"], ring=True))
        self._item(g2, "Names of the critical points", "show:cp_labels", S["cp_labels"])
        F = vw.flow
        if F["basin_paths"] or F["ias_paths"] or F["envelopes"]:
            g3 = self._group("Gradient field & atoms", "basin_paths")
            if F["basin_paths"]:
                self._item(g3, "Atomic basin paths", "show:basin_paths", S["basin_paths"], "basin_paths")
            if F["ias_paths"]:
                self._item(g3, "Interatomic-surface paths", "show:ias_paths", S["ias_paths"], "ias_paths")
            if F["envelopes"]:
                iso = F.get("rho_iso") or 0.001
                self._item(g3, f"Atomic envelopes (ρ = {iso:g})", "show:envelopes", S["envelopes"], "envelopes")
            at2 = QTreeWidgetItem(g3, ["Atoms shown in these layers"])
            at2.setFlags(at2.flags() & ~Qt.ItemIsUserCheckable)
            for n in vw.nodes:
                self._item(at2, n["label"], "flow_atom", n["i"] in vw.flow_atoms, icon=_dot(n["color"]), data=n["i"])
            at2.setExpanded(False)
        if vw.lcps:
            g4 = self._group("Atomic Laplacian critical points", "neg_laplacian")
            self._item(g4, "Show", "show:laplacian_cps", S["laplacian_cps"], "neg_laplacian")
            present = []
            for c in vw.lcps:
                if c["type"] not in present:
                    present.append(c["type"])
            ty = QTreeWidgetItem(g4, ["Types"])
            ty.setFlags(ty.flags() & ~Qt.ItemIsUserCheckable)
            order = ["CC", "saddle(3,+1)", "saddle(3,-1)", "CD", "CC ring", "CD ring", "saddle ring"]
            for t in [t for t in order if t in present]:
                n = sum(1 for c in vw.lcps if c["type"] == t)
                self._item(ty, f"{theme.LCP_SHORT.get(t, t)} ({n})", "lcp_type", t in vw.lcp_types,
                           theme.LCP_HELP.get(t), _dot(theme.LCP_COLORS.get(t, "#999"), ring="ring" in t), data=t)
            ty.setExpanded(True)
            aa = QTreeWidgetItem(g4, ["Atoms"])
            aa.setFlags(aa.flags() & ~Qt.ItemIsUserCheckable)
            labs = []
            for c in vw.lcps:
                if c["atom"] not in labs:
                    labs.append(c["atom"])
            for lab in labs:
                n = sum(1 for c in vw.lcps if c["atom"] == lab)
                self._item(aa, f"{lab} ({n} points)", "lcp_atom", lab in vw.lcp_atoms, data=lab)
            aa.setExpanded(True)
        if vw.planes:
            g7 = self._group("Plane maps")
            it = self._item(g7, f"Show the plane maps ({len(vw.planes)})", "show:planes", S.get("planes", True))
            for pl in vw.planes:
                self._item(it, pl["name"], "plane", pl["visible"], data=pl["name"])
            it.setExpanded(True)
        if vw.iso:
            g5 = self._group("Isosurface", "isosurface")
            self._item(g5, "Show the isosurface", "show:isosurface", S["isosurface"], "isosurface")
        g6 = self._group("Guides")
        self._item(g6, "Cartesian axes (Å)", "show:cart_axes", S["cart_axes"])
        self._item(g6, "Orientation axes (corner)", "show:triad", S["triad"])
        self._building = False
        if vw.results is not None:
            self.summary.setText("<br>".join(vw.results.summary_lines()))

    def _changed(self, it, col):
        if self._building:
            return
        key, data = it.data(0, Qt.UserRole) or (None, None)
        on = it.checkState(0) == Qt.Checked
        vw = self.view
        if key is None:
            return
        if key.startswith("show:"):
            vw.set_show(key[5:], on)
            return
        target = {"atom": vw.hidden_atoms, "cp": vw.hidden_cps}.get(key)
        if target is not None:
            (target.discard if on else target.add)(data)
        elif key == "flow_atom":
            (vw.flow_atoms.add if on else vw.flow_atoms.discard)(data)
        elif key == "lcp_atom":
            (vw.lcp_atoms.add if on else vw.lcp_atoms.discard)(data)
        elif key == "plane":
            for pl in vw.planes:
                if pl["name"] == data:
                    pl["visible"] = on
        elif key == "lcp_type":
            (vw.lcp_types.add if on else vw.lcp_types.discard)(data)
        vw.update()


class AppearanceDialog(QDialog):
    """View ▸ Appearance: sizes, background and guides; changes apply at once."""

    def __init__(self, view, settings=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Appearance of the 3D view — CATRINA")
        self.view = view
        self.settings = settings
        f = QFormLayout(self)
        self.sliders = {}
        for key, lab, lo, hi in (("atom", "Atom size", 20, 400), ("path", "Bond path width", 20, 400),
                                 ("cp", "Critical point size", 20, 400), ("lcp", "Laplacian CP size", 20, 400),
                                 ("label", "Label size", 50, 300)):
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setValue(int(round(100 * float(view.style.get(key, 1.0)))))
            val = QLabel(f"{s.value()} %")
            s.valueChanged.connect(lambda x, k=key, l_=val: (l_.setText(f"{x} %"), self.view.set_style(k, x / 100.0),
                                                             self._save()))
            h = QHBoxLayout(); h.addWidget(s, 1); h.addWidget(val)
            f.addRow(lab, h)
            self.sliders[key] = s
        self.bg = QComboBox()
        for k, t in (("theme", "Theme colour"), ("black", "Black"), ("white", "White (for papers)")):
            self.bg.addItem(t, k)
        self.bg.setCurrentIndex(max(0, self.bg.findData(view.style.get("background", "theme"))))
        self.bg.currentIndexChanged.connect(lambda: (self.view.set_style("background", self.bg.currentData()), self._save()))
        f.addRow("Background", self.bg)
        self.env = QComboBox()
        for k, t in (("dots", "Dots"), ("solid", "Solid surface"), ("glass", "Transparent surface")):
            self.env.addItem(t, k)
        self.env.setCurrentIndex(max(0, self.env.findData(view.style.get("env_style", "dots"))))
        self.env.currentIndexChanged.connect(lambda: (self.view.set_style("env_style", self.env.currentData()), self._save()))
        f.addRow("Atomic envelopes", self.env)
        self.persp = QCheckBox("Perspective")
        self.persp.setChecked(bool(view.style.get("perspective", True)))
        self.persp.toggled.connect(lambda on: (self.view.set_style("perspective", on), self._save()))
        f.addRow(self.persp)
        self.axes = QCheckBox("Cartesian axes x, y, z through the origin (ticks every 1 Å)")
        self.axes.setChecked(view.show.get("cart_axes", False))
        self.axes.toggled.connect(lambda on: (self.view.set_show("cart_axes", on), self.view.contents_changed.emit()))
        f.addRow(self.axes)
        self.triad = QCheckBox("Small orientation axes in the corner")
        self.triad.setChecked(view.show.get("triad", True))
        self.triad.toggled.connect(lambda on: (self.view.set_show("triad", on), self.view.contents_changed.emit()))
        f.addRow(self.triad)
        b = QPushButton("Default sizes")
        b.clicked.connect(self._defaults)
        close = QPushButton("Close"); close.clicked.connect(self.accept)
        h = QHBoxLayout(); h.addWidget(b); h.addStretch(1); h.addWidget(close)
        f.addRow(h)

    def _defaults(self):
        for s in self.sliders.values():
            s.setValue(100)

    def _save(self):
        if self.settings is not None:
            self.settings.view_style = dict(self.view.style)
