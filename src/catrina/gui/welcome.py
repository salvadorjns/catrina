"""Home page: what CATRINA is and what it does, with the first steps."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QVBoxLayout, QWidget)

import catrina
from catrina.gui import theme

STEPS = [
    ("1", "Prepare", "A structure (draw it, paste XYZ or SMILES, or open .xyz/.mol/.sdf/.pdb) or an ORCA .gbw. No ORCA needed."),
    ("2", "Run", "Four-component Dirac-Hartree-Fock, X2C decoupling and the QTAIM analysis; follow every stage."),
    ("3", "Explore", "Molecular graph in 3D, atomic Laplacian critical points, maps on any plane, isosurfaces."),
]


class WelcomePage(QWidget):
    generate = Signal()
    run = Signal()
    open_results = Signal()
    open_recent = Signal(str)
    cite = Signal()
    examples = Signal()
    calculations = Signal()

    def __init__(self, recent: list, parent=None):
        super().__init__(parent)
        c = theme.colors()
        outer = QHBoxLayout(self)
        outer.setContentsMargins(40, 30, 40, 30)
        outer.addStretch(1)
        body = QVBoxLayout()
        outer.addLayout(body, 6)
        outer.addStretch(1)

        top = QHBoxLayout()
        logo = QLabel()
        pm = QPixmap(str(theme.RESOURCES / "catrina_256.png"))
        logo.setPixmap(pm.scaled(190, 190, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        top.addWidget(logo, 0, Qt.AlignTop)
        tv = QVBoxLayout()
        title = QLabel(catrina.NAME)
        title.setStyleSheet(f"font-size: 40pt; font-weight: 800; letter-spacing: 6px; color: {c['text']};")
        meaning = QLabel(_acronym_html(catrina.MEANING, c))
        meaning.setTextFormat(Qt.RichText)
        meaning.setStyleSheet("font-size: 13pt;")
        meaning.setWordWrap(True)
        tag = QLabel(f"<i>{catrina.TAGLINE}</i> · version {catrina.__version__}")
        tag.setStyleSheet(f"color: {c['muted']}; font-size: 10.5pt;")
        desc = QLabel(catrina.DESCRIPTION)
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 10.5pt; line-height: 140%;")
        tv.addWidget(title)
        tv.addWidget(meaning)
        tv.addWidget(tag)
        tv.addSpacing(10)
        tv.addWidget(desc)
        top.addSpacing(24)
        top.addLayout(tv, 1)
        body.addLayout(top)
        body.addSpacing(18)

        steps = QGridLayout()
        steps.setHorizontalSpacing(14)
        for i, (n, head, text) in enumerate(STEPS):
            card = QFrame()
            card.setStyleSheet(f"QFrame {{ background: {c['bg1']}; border: 1px solid {c['border']}; border-radius: 12px; }}")
            cv = QVBoxLayout(card)
            cv.setContentsMargins(16, 14, 16, 14)
            h = QLabel(f"<span style='color:{c['accent']}; font-size:18pt; font-weight:800'>{n}</span>"
                       f"&nbsp;&nbsp;<span style='font-size:12pt; font-weight:700'>{head}</span>")
            h.setStyleSheet("border: none;")
            t = QLabel(text)
            t.setWordWrap(True)
            t.setStyleSheet(f"color: {c['muted']}; border: none;")
            cv.addWidget(h)
            cv.addWidget(t)
            steps.addWidget(card, 0, i)
        body.addLayout(steps)
        body.addSpacing(16)

        big = QPushButton("  Calculate…   every calculation CATRINA can do, one button each")
        big.setProperty("role", "primary")
        big.setMinimumHeight(54)
        big.setStyleSheet("font-size: 13pt;")
        big.setToolTip("Calculations hub (Ctrl+K): SCF, relativity, Dirac, structure, spectra, properties, bonding "
                       "analysis, IQA, environment, dynamics, QTAIM and figures; each opens a form that asks for "
                       "the files it needs")
        big.setAccessibleName("Calculate: open the calculations hub")
        big.clicked.connect(self.calculations.emit)
        body.addWidget(big)
        body.addSpacing(10)
        btns = QHBoxLayout()
        b1 = QPushButton("New molecule (draw, XYZ or SMILES)")
        b1.clicked.connect(self.generate.emit)
        b2 = QPushButton("Run QTAIM on structures or .gbw files")
        b2.clicked.connect(self.run.emit)
        b3 = QPushButton("Open results")
        b3.clicked.connect(self.open_results.emit)
        b4 = QPushButton("Examples: every calculation, ready to run")
        b4.setToolTip("Help > Examples gallery (F2): SCF, relativistic Hamiltonians, spectra, properties, IQA, "
                      "QTAIM and more, each with an explanation and the output it gives")
        b4.clicked.connect(self.examples.emit)
        for b in (b1, b2, b3, b4):
            b.setMinimumHeight(40)
            btns.addWidget(b)
        body.addLayout(btns)
        body.addSpacing(16)

        lab = QLabel("Recent results")
        lab.setProperty("role", "subtitle")
        body.addWidget(lab)
        self.recent = QListWidget()
        self.recent.setMaximumHeight(150)
        self.recent.itemActivated.connect(lambda it: self.open_recent.emit(it.data(Qt.UserRole)))
        body.addWidget(self.recent)
        self.set_recent(recent)
        from catrina import citation
        cite = QLabel(f"<b>If you publish results obtained with CATRINA, please cite:</b><br>{citation.apa_html()}"
                      f"<br><a href='cite' style='color:{c['accent']}'>Copy the citation (BibTeX for LaTeX, or APA)…</a>")
        cite.setWordWrap(True)
        cite.setTextFormat(Qt.RichText)
        cite.setTextInteractionFlags(Qt.TextBrowserInteraction)
        cite.linkActivated.connect(lambda _l: self.cite.emit())
        body.addSpacing(8)
        body.addWidget(cite)
        story = QLabel(f"<b>About the name.</b> {catrina.NAME_STORY}")
        story.setWordWrap(True)
        story.setStyleSheet(f"color: {c['muted']}; font-size: 9.5pt;")
        body.addSpacing(8)
        body.addWidget(story)
        body.addStretch(1)

    def set_recent(self, recent: list):
        self.recent.clear()
        for p in recent:
            if Path(p).exists():
                it = QListWidgetItem(f"{Path(p).parent.name} / {Path(p).name}")
                it.setToolTip(p)
                it.setData(Qt.UserRole, p)
                self.recent.addItem(it)
        if self.recent.count() == 0:
            it = QListWidgetItem("No results opened yet. Double-click a recent result to open it.")
            it.setFlags(Qt.NoItemFlags)
            self.recent.addItem(it)


def _acronym_html(meaning: str, c: dict) -> str:
    words = meaning.replace(":", " :").split()
    out = []
    for w in words:
        if w in ("via", "and", ":"):
            out.append(f"<span style='color:{c['muted']}'>{w}</span>" if w != ":" else ":")
        else:
            out.append(f"<span style='color:{c['accent']}; font-weight:800'>{w[0]}</span>{w[1:]}")
    return " ".join(out).replace(" :", ":")
