"""Molecule builder: draw a molecule (or type a SMILES / open a file) and get 3D coordinates.

Drawing: pick an element and click on the canvas to place an atom; drag from an atom to draw a
bond to a new atom (or to an existing one); click a bond to change its order (single, double,
triple); right click an atom or bond for more (charge, element, delete).  Hydrogens are added
automatically.  'Make 3D' embeds the molecule with RDKit (ETKDG) and optimises it with the UFF
force field — a starting geometry, to be optimised with ORCA ('Opt') before production runs.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMenu, QMessageBox, QPushButton, QSplitter, QToolButton, QVBoxLayout, QWidget)

from catrina import orca
from catrina.gui import theme
from catrina.gui.canvas3d import MoleculeView

COMMON = ["C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si"]


class SketchCanvas(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 380)
        self.setMouseTracking(True)
        self.atoms: list = []      # dicts: x, y, el, charge
        self.bonds: dict = {}      # (i, j) with i < j -> order
        self.element = "C"
        self.order = 1
        self.erase = False
        self._press = None
        self._hover = None
        self._undo: list = []

    # ------------------------------------------------------------------ model
    def snapshot(self):
        self._undo.append(([dict(a) for a in self.atoms], dict(self.bonds)))
        self._undo = self._undo[-50:]

    def undo(self):
        if self._undo:
            self.atoms, self.bonds = self._undo.pop()
            self.changed.emit(); self.update()

    def clear(self):
        self.snapshot()
        self.atoms, self.bonds = [], {}
        self.changed.emit(); self.update()

    def _atom_at(self, p, r=13):
        best, bd = None, r
        for i, a in enumerate(self.atoms):
            d = math.hypot(a["x"] - p.x(), a["y"] - p.y())
            if d <= bd:
                best, bd = i, d
        return best

    def _bond_at(self, p, tol=6):
        for (i, j) in self.bonds:
            a, b = self.atoms[i], self.atoms[j]
            ax, ay, bx, by = a["x"], a["y"], b["x"], b["y"]
            L2 = (bx - ax) ** 2 + (by - ay) ** 2 or 1
            t = max(0.0, min(1.0, ((p.x() - ax) * (bx - ax) + (p.y() - ay) * (by - ay)) / L2))
            if math.hypot(ax + t * (bx - ax) - p.x(), ay + t * (by - ay) - p.y()) <= tol and 0.15 < t < 0.85:
                return (i, j)
        return None

    def _delete_atom(self, i):
        self.atoms.pop(i)
        nb = {}
        for (a, b), o in self.bonds.items():
            if i in (a, b):
                continue
            a2, b2 = a - (a > i), b - (b > i)
            nb[(min(a2, b2), max(a2, b2))] = o
        self.bonds = nb

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, ev):
        p = ev.position()
        if ev.button() == Qt.RightButton:
            self._context(p, ev.globalPosition().toPoint())
            return
        self._press = (p, self._atom_at(p))

    def mouseMoveEvent(self, ev):
        self._hover = ev.position()
        self.update()

    def mouseReleaseEvent(self, ev):
        if self._press is None or ev.button() != Qt.LeftButton:
            return
        p0, i0 = self._press
        p = ev.position()
        self._press = None
        moved = math.hypot(p.x() - p0.x(), p.y() - p0.y()) > 8
        self.snapshot()
        if self.erase:
            i = self._atom_at(p)
            if i is not None:
                self._delete_atom(i)
            else:
                b = self._bond_at(p)
                if b:
                    del self.bonds[b]
        elif not moved:
            if i0 is not None:
                a = self.atoms[i0]
                if a["el"] != self.element:
                    a["el"] = self.element
                else:   # click on an atom with the same element: grow a bonded atom
                    ang = self._free_angle(i0)
                    self.atoms.append({"x": a["x"] + 44 * math.cos(ang), "y": a["y"] + 44 * math.sin(ang),
                                       "el": self.element, "charge": 0})
                    self.bonds[(i0, len(self.atoms) - 1)] = self.order
            else:
                b = self._bond_at(p)
                if b:
                    self.bonds[b] = self.bonds[b] % 3 + 1
                else:
                    self.atoms.append({"x": p.x(), "y": p.y(), "el": self.element, "charge": 0})
        else:
            if i0 is None:
                self.atoms.append({"x": p0.x(), "y": p0.y(), "el": self.element, "charge": 0})
                i0 = len(self.atoms) - 1
            j = self._atom_at(p)
            if j is None:
                self.atoms.append({"x": p.x(), "y": p.y(), "el": self.element, "charge": 0})
                j = len(self.atoms) - 1
            if j != i0:
                k = (min(i0, j), max(i0, j))
                self.bonds[k] = self.order if k not in self.bonds else self.bonds[k] % 3 + 1
        self.changed.emit()
        self.update()

    def _free_angle(self, i):
        a = self.atoms[i]
        angs = [math.atan2(self.atoms[j]["y"] - a["y"], self.atoms[j]["x"] - a["x"])
                for (x, y) in self.bonds for j in ((y,) if x == i else (x,) if y == i else ())]
        if not angs:
            return -math.pi / 6
        best, gap = 0.0, -1
        for k in range(36):
            t = k * math.pi / 18
            g = min(abs((t - u + math.pi) % (2 * math.pi) - math.pi) for u in angs)
            if g > gap:
                best, gap = t, g
        return best

    def _context(self, p, gpos):
        i = self._atom_at(p)
        b = self._bond_at(p) if i is None else None
        m = QMenu(self)
        if i is not None:
            a = self.atoms[i]
            m.addSection(f"{a['el']} (charge {a['charge']:+d})")
            for q in (+1, -1, 0):
                m.addAction(f"Formal charge {q:+d}" if q else "Formal charge 0",
                            lambda q=q: (self.snapshot(), a.__setitem__("charge", q), self.changed.emit(), self.update()))
            m.addAction(f"Change to {self.element}",
                        lambda: (self.snapshot(), a.__setitem__("el", self.element), self.changed.emit(), self.update()))
            m.addAction("Delete atom", lambda: (self.snapshot(), self._delete_atom(i), self.changed.emit(), self.update()))
        elif b is not None:
            for o, t in ((1, "Single"), (2, "Double"), (3, "Triple")):
                m.addAction(f"{t} bond", lambda o=o: (self.snapshot(), self.bonds.__setitem__(b, o), self.changed.emit(),
                                                      self.update()))
            m.addAction("Delete bond", lambda: (self.snapshot(), self.bonds.pop(b), self.changed.emit(), self.update()))
        else:
            return
        m.exec(gpos)

    # ------------------------------------------------------------------ paint
    def paintEvent(self, ev):
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(c["bg1"]))
        if not self.atoms:
            p.setPen(QColor(c["muted"]))
            p.drawText(QRectF(self.rect()), Qt.AlignCenter,
                       "Pick an element above, then click here to place atoms.\nDrag from an atom to draw a bond.\n"
                       "Click a bond to change its order.  Hydrogens are added automatically.")
        fg = QColor(c["text"])
        for (i, j), o in self.bonds.items():
            a, b = self.atoms[i], self.atoms[j]
            dx, dy = b["x"] - a["x"], b["y"] - a["y"]
            L = math.hypot(dx, dy) or 1
            nx, ny = -dy / L * 4, dx / L * 4
            offs = {1: [0], 2: [-0.6, 0.6], 3: [-1.1, 0, 1.1]}[o]
            p.setPen(QPen(fg, 2))
            for f in offs:
                p.drawLine(QPointF(a["x"] + f * nx, a["y"] + f * ny), QPointF(b["x"] + f * nx, b["y"] + f * ny))
        font = QFont(self.font()); font.setBold(True); font.setPixelSize(15)
        p.setFont(font)
        for a in self.atoms:
            col = QColor(theme.element_color(a["el"]))
            p.setPen(QPen(col.darker(130), 1.2))
            p.setBrush(QColor(c["bg1"]))
            p.drawEllipse(QPointF(a["x"], a["y"]), 12, 12)
            p.setPen(col if col.lightness() > 60 else fg)
            p.drawText(QRectF(a["x"] - 14, a["y"] - 10, 28, 20), Qt.AlignCenter, a["el"])
            if a["charge"]:
                p.setPen(QColor(c["accent"]))
                p.drawText(QPointF(a["x"] + 10, a["y"] - 9), f"{a['charge']:+d}".replace("+1", "+").replace("-1", "−"))
        if self._press is not None and self._hover is not None and not self.erase:
            p0, _ = self._press
            p.setPen(QPen(QColor(c["accent"]), 1.5, Qt.DashLine))
            p.drawLine(p0, self._hover)
        p.end()

    # ------------------------------------------------------------------ RDKit
    def to_rdkit(self):
        from rdkit import Chem
        m = Chem.RWMol()
        for a in self.atoms:
            at = Chem.Atom(a["el"])
            at.SetFormalCharge(int(a["charge"]))
            m.AddAtom(at)
        bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
        for (i, j), o in self.bonds.items():
            m.AddBond(i, j, bt[o])
        mol = m.GetMol()
        Chem.SanitizeMol(mol)
        return mol

    def from_rdkit(self, mol):
        from rdkit.Chem import AllChem
        from rdkit import Chem
        mol = Chem.RemoveHs(mol, sanitize=False) if mol.GetNumAtoms() > 1 else mol
        mol = Chem.RWMol(mol)
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)      # aromatic rings as alternating single/double bonds
        except Exception:
            pass
        AllChem.Compute2DCoords(mol)
        conf = mol.GetConformer()
        xs = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
        if not xs:
            return
        minx = min(q.x for q in xs); maxx = max(q.x for q in xs)
        miny = min(q.y for q in xs); maxy = max(q.y for q in xs)
        sc = 44.0 / 1.5
        cx = self.width() / 2 - (minx + maxx) / 2 * sc
        cy = self.height() / 2 + (miny + maxy) / 2 * sc
        self.snapshot()
        self.atoms = [{"x": cx + q.x * sc, "y": cy - q.y * sc, "el": mol.GetAtomWithIdx(i).GetSymbol(),
                       "charge": mol.GetAtomWithIdx(i).GetFormalCharge()} for i, q in enumerate(xs)]
        order = {1.0: 1, 2.0: 2, 3.0: 3, 1.5: 2}
        self.bonds = {}
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            self.bonds[(min(i, j), max(i, j))] = order.get(b.GetBondTypeAsDouble(), 1)
        self.changed.emit(); self.update()


def embed_3d(mol, seed: int = 20261117):
    """RDKit 3D geometry: hydrogens added, ETKDG embedding, UFF (or MMFF) optimisation."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    if AllChem.EmbedMolecule(mh, ps) != 0:
        ps.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, ps) != 0:
            raise RuntimeError("RDKit could not build 3D coordinates for this structure")
    note = ""
    try:
        if AllChem.MMFFHasAllMoleculeParams(mh):
            AllChem.MMFFOptimizeMolecule(mh, maxIters=2000)
            note = "MMFF94"
        elif AllChem.UFFHasAllMoleculeParams(mh):
            AllChem.UFFOptimizeMolecule(mh, maxIters=2000)
            note = "UFF"
        else:
            note = "no force field (embedding only)"
    except Exception:
        note = "force field failed (embedding only)"
    conf = mh.GetConformer()
    syms = [a.GetSymbol() for a in mh.GetAtoms()]
    xyz = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z) for i in range(len(syms))]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mh.GetBonds()]
    charge = Chem.GetFormalCharge(mh)
    radicals = sum(a.GetNumRadicalElectrons() for a in mh.GetAtoms())
    nelec = sum(a.GetAtomicNum() for a in mh.GetAtoms()) - charge
    mult = radicals + 1
    if (nelec + mult) % 2 == 0:          # spin multiplicity and electron count must have opposite parity
        mult = 1 if nelec % 2 == 0 else 2
    return syms, xyz, bonds, charge, mult, note


class BuilderDialog(QDialog):
    """Returns (xyz text, charge, multiplicity, name) through ``result_xyz``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Build a molecule — CATRINA")
        self.resize(1180, 680)
        self.result_xyz = None
        v = QVBoxLayout(self)
        # element and tool bar
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Element"))
        self.group = QButtonGroup(self)
        for el in COMMON:
            b = QToolButton(); b.setText(el); b.setCheckable(True); b.setMinimumWidth(34)
            b.setStyleSheet(f"QToolButton:checked {{ background: {theme.colors()['accent']}; color: black; }}")
            self.group.addButton(b)
            b.clicked.connect(lambda _=False, el=el: self._set_el(el))
            bar.addWidget(b)
            if el == "C":
                b.setChecked(True)
        self.other = QComboBox()
        self.other.addItem("other…")
        for sym in orca._ELEMENTS:
            if sym not in COMMON:
                self.other.addItem(sym)
        self.other.currentTextChanged.connect(lambda t: t != "other…" and self._set_el(t, from_combo=True))
        bar.addWidget(self.other)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Bond"))
        self.bgroup = QButtonGroup(self)
        for o, t in ((1, "—"), (2, "="), (3, "≡")):
            b = QToolButton(); b.setText(t); b.setCheckable(True); b.setMinimumWidth(30)
            b.setToolTip({1: "single", 2: "double", 3: "triple"}[o] + " bond for new bonds")
            b.setStyleSheet(f"QToolButton:checked {{ background: {theme.colors()['accent']}; color: black; }}")
            self.bgroup.addButton(b)
            b.clicked.connect(lambda _=False, o=o: setattr(self.sketch, "order", o))
            bar.addWidget(b)
            if o == 1:
                b.setChecked(True)
        bar.addSpacing(12)
        self.erase = QToolButton(); self.erase.setText("Erase"); self.erase.setCheckable(True)
        self.erase.toggled.connect(lambda on: setattr(self.sketch, "erase", on))
        bar.addWidget(self.erase)
        undo = QPushButton("Undo"); undo.clicked.connect(lambda: self.sketch.undo())
        clear = QPushButton("Clear"); clear.clicked.connect(lambda: self.sketch.clear())
        bar.addWidget(undo); bar.addWidget(clear)
        bar.addStretch(1)
        v.addLayout(bar)
        sm = QHBoxLayout()
        sm.addWidget(QLabel("or SMILES"))
        self.smiles = QLineEdit()
        self.smiles.setPlaceholderText("e.g. c1ccccc1 (benzene), O=C=O, F[U](F)(F)(F)(F)F, [Au]Cl … then press Enter")
        self.smiles.returnPressed.connect(self._from_smiles)
        sm.addWidget(self.smiles, 1)
        b = QPushButton("Load SMILES"); b.clicked.connect(self._from_smiles); sm.addWidget(b)
        b = QPushButton("Open file (.mol, .sdf, .pdb, .xyz)…"); b.clicked.connect(self._open); sm.addWidget(b)
        v.addLayout(sm)
        split = QSplitter(Qt.Horizontal)
        self.sketch = SketchCanvas()
        split.addWidget(self.sketch)
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 0, 0, 0)
        self.view = MoleculeView()
        rv.addWidget(self.view, 1)
        self.info = QLabel("Draw the molecule on the left and press Make 3D.")
        self.info.setWordWrap(True); self.info.setProperty("role", "hint")
        rv.addWidget(self.info)
        split.addWidget(right)
        split.setSizes([560, 560])
        v.addWidget(split, 1)
        bh = QHBoxLayout()
        self.name = QLineEdit(); self.name.setPlaceholderText("name of the molecule")
        bh.addWidget(QLabel("Name")); bh.addWidget(self.name)
        make = QPushButton("Make 3D (add H, optimise)"); make.clicked.connect(self._make3d)
        self.use = QPushButton("Use this molecule"); self.use.setProperty("role", "primary"); self.use.setEnabled(False)
        self.use.clicked.connect(self.accept)
        cancel = QPushButton("Cancel"); cancel.clicked.connect(self.reject)
        bh.addStretch(1); bh.addWidget(make); bh.addWidget(self.use); bh.addWidget(cancel)
        v.addLayout(bh)
        self.sketch.changed.connect(lambda: self.use.setEnabled(False))
        self._geom = None

    def _set_el(self, el, from_combo=False):
        self.sketch.element = el
        if from_combo:
            for b in self.group.buttons():
                b.setChecked(False)
        self.erase.setChecked(False)

    def _from_smiles(self):
        from rdkit import Chem
        s = self.smiles.text().strip()
        if not s:
            return
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            QMessageBox.warning(self, "SMILES", "RDKit could not read this SMILES.")
            return
        self.sketch.from_rdkit(mol)
        self._make3d()

    def _open(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Open a structure", "", "Structures (*.mol *.sdf *.pdb *.xyz)")
        if not fn:
            return
        try:
            if fn.lower().endswith(".xyz"):
                atoms = orca.read_xyz(fn)
                self._geom = ([a[0] for a in atoms], [a[1:] for a in atoms], [], 0, 1, "from file")
                self._show_geom()
                return
            from rdkit import Chem
            mol = (Chem.MolFromPDBFile(fn, removeHs=False) if fn.lower().endswith(".pdb")
                   else Chem.MolFromMolFile(fn, removeHs=False))
            if mol is None:
                raise ValueError("RDKit could not read the file")
            if mol.GetNumConformers() and mol.GetConformer().Is3D():
                conf = mol.GetConformer()
                syms = [a.GetSymbol() for a in mol.GetAtoms()]
                xyz = [tuple(conf.GetAtomPosition(i)) for i in range(len(syms))]
                bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
                from rdkit import Chem as C
                self._geom = (syms, xyz, bonds, C.GetFormalCharge(mol), 1, "from file")
                self.sketch.from_rdkit(mol)
                self._show_geom()
            else:
                self.sketch.from_rdkit(mol)
                self._make3d()
        except Exception as exc:
            QMessageBox.warning(self, "Open", f"Could not read {fn}:\n{exc}")

    def _make3d(self):
        if not self.sketch.atoms:
            return
        try:
            mol = self.sketch.to_rdkit()
            self._geom = embed_3d(mol)
        except Exception as exc:
            QMessageBox.warning(self, "Make 3D", f"The structure is not valid yet:\n{exc}\n\n"
                                "Check the valences (bond orders, formal charges).")
            return
        self._show_geom()

    def _show_geom(self):
        syms, xyz, bonds, charge, mult, note = self._geom
        if not bonds:
            from catrina.gui.theme import covalent_radius
            import numpy as np
            X = np.asarray(xyz, float)
            bonds = [(i, j) for i in range(len(syms)) for j in range(i + 1, len(syms))
                     if np.linalg.norm(X[i] - X[j]) < 1.2 * (covalent_radius(syms[i]) + covalent_radius(syms[j]))]
        self.view.load_geometry(syms, xyz, bonds)
        from collections import Counter
        f = Counter(syms)
        formula = "".join(f"{e}{f[e] if f[e] > 1 else ''}" for e in sorted(f, key=lambda e: (e != "C", e != "H", e)))
        self.info.setText(f"{formula}: {len(syms)} atoms, charge {charge:+d}, multiplicity {mult}; geometry from "
                          f"{note}. This is a starting geometry: add 'Opt' to the ORCA keywords to optimise it.")
        if not self.name.text() or self.name.text() == getattr(self, "_auto_name", None):
            self.name.setText(formula)
            self._auto_name = formula
        self.result_xyz = ("\n".join(f"{s:<3s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(syms, xyz)),
                           charge, mult, self.name.text().strip() or formula)
        self.use.setEnabled(True)

    def accept(self):
        if self.result_xyz is not None:
            xyz, ch, mu, _ = self.result_xyz
            self.result_xyz = (xyz, ch, mu, self.name.text().strip() or self.result_xyz[3])
        super().accept()
