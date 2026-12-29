"""Colours, fonts and the Qt style sheet of the CATRINA interface."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QIcon, QPalette

RESOURCES = Path(__file__).resolve().parent.parent / "resources"

# the pigments of the painted books (the same palette as the manual, the .log and the HTML report): grana
# cochinilla, gold, Maya blue, jade, over obsidian (dark) or amate bark paper (light)
DARK = {
    "bg0": "#16110E", "bg1": "#1F1813", "bg2": "#2A211B", "bg3": "#362B23", "border": "#4A3B30",
    "text": "#F3E6CC", "muted": "#BFAE95", "accent": "#D9A62E", "accent2": "#C9384F",
    "success": "#3FA36F", "warn": "#E0B44C", "error": "#E5484D", "info": "#3B9CC2",
    "viewer_bg_top": "#241C16", "viewer_bg_bottom": "#0F0C0A",
}
LIGHT = {
    "bg0": "#F6EEDD", "bg1": "#FBF6EA", "bg2": "#F0E5CE", "bg3": "#E6D8BC", "border": "#D2C2A2",
    "text": "#1E1714", "muted": "#6E5D4C", "accent": "#A8740F", "accent2": "#9B1B30",
    "success": "#2E7D57", "warn": "#B58900", "error": "#C62828", "info": "#1F7A9C",
    "viewer_bg_top": "#FFFFFF", "viewer_bg_bottom": "#EFE6D4",
}

# CP and Laplacian-CP colour codes, shared by the viewer, the maps and the legends
CP_COLORS = {"NCP": "#9A9AA8", "BCP": "#2FB344", "RCP": "#E5484D", "CCP": "#3B82F6", "NNA": "#F2C200",
             "RING": "#2FB344"}
CP_NAMES = {"BCP": "(3,-1) bond critical point", "RCP": "(3,+1) ring critical point",
            "CCP": "(3,+3) cage critical point", "NNA": "(3,-3) non-nuclear attractor",
            "RING": "critical ring (rank 2, axial symmetry)"}
LCP_COLORS = {"CC": "#E4007C", "saddle(3,+1)": "#00B3C7", "saddle(3,-1)": "#FF8A1F", "CD": "#4C6EF5",
              "CC ring": "#E4007C", "CD ring": "#4C6EF5", "saddle ring": "#B9A23A"}
LCP_NAMES = {   # Bader 1990; Bader, MacDougall & Lau 1984; Gillespie & Popelier 2001
    "CC": "(3,-3) of L: charge concentration (bonded or lone pair)",
    "saddle(3,+1)": "(3,+1) of L: charge depletion on the valence shell (a 'hole', Lewis acid site)",
    "saddle(3,-1)": "(3,-1) of L: saddle joining two concentrations",
    "CD": "(3,+3) of L: minimum of L (strongest local depletion)",
    "CC ring": "ring of charge concentration (linear molecule)",
    "CD ring": "ring of minima of L (linear molecule)",
    "saddle ring": "ring of saddle points of L (linear molecule)",
}
LCP_SHORT = {"CC": "CC (3,−3)", "saddle(3,+1)": "hole (3,+1)", "saddle(3,-1)": "saddle (3,−1)", "CD": "min (3,+3)",
             "CC ring": "CC ring", "CD ring": "min ring", "saddle ring": "saddle ring"}
LCP_HELP = {"CC": "LCP_CC", "saddle(3,+1)": "LCP_S3", "saddle(3,-1)": "LCP_S1", "CD": "LCP_CD",
            "CC ring": "LCP_ring", "CD ring": "LCP_ring", "saddle ring": "LCP_ring"}

# CPK-like element colours (Jmol palette, abbreviated) and covalent radii (angstrom)
ELEMENT_COLORS = {
    "H": "#F2F2F2", "He": "#D9FFFF", "Li": "#CC80FF", "Be": "#C2FF00", "B": "#FFB5B5", "C": "#606060",
    "N": "#3050F8", "O": "#FF0D0D", "F": "#90E050", "Ne": "#B3E3F5", "Na": "#AB5CF2", "Mg": "#8AFF00",
    "Al": "#BFA6A6", "Si": "#F0C8A0", "P": "#FF8000", "S": "#FFFF30", "Cl": "#1FF01F", "Ar": "#80D1E3",
    "K": "#8F40D4", "Ca": "#3DFF00", "Br": "#A62929", "I": "#940094", "Xe": "#429EB0", "Au": "#FFD123",
    "Hg": "#B8B8D0", "Pt": "#D0D0E0", "Ag": "#C0C0C0", "Cu": "#C88033", "Fe": "#E06633", "Zn": "#7D80B0",
    "Pb": "#575961", "Bi": "#9E4FB5", "Tl": "#A6544D", "Rn": "#428296", "U": "#008FFF", "Th": "#00BAFF",
    "Pu": "#006BFF", "Cn": "#FF1493", "Fl": "#FF1493", "Og": "#FF1493", "Cr": "#8A99C7", "Mo": "#54B5B5",
    "W": "#2194D6", "Re": "#267DAB", "Os": "#266696", "Ir": "#175487", "At": "#754F45", "Ts": "#FF1493",
    "Nh": "#FF1493", "Mc": "#FF1493", "Lv": "#FF1493", "Rg": "#FF1493", "Ds": "#FF1493", "Sn": "#668080",
    "Ge": "#668F8F", "Ga": "#C28F8F", "In": "#A67573", "Sb": "#9E63B5", "Te": "#D47A00", "Se": "#FFA100",
    "As": "#BD80E3", "Kr": "#5CB8D1", "NNA": "#F2C200",
}
COVALENT_RADII = {  # angstrom; Cordero et al., Dalton Trans. 2008, 2832 (as in the HTML viewer)
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20,
    "Kr": 1.16, "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46,
    "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39,
    "Xe": 1.40, "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Sm": 1.98,
    "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87,
    "Lu": 1.87, "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36,
    "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Po": 1.40, "At": 1.50, "Rn": 1.50, "Fr": 2.60,
    "Ra": 2.21, "Ac": 2.15, "Th": 2.06, "Pa": 2.00, "U": 1.96, "Np": 1.90, "Pu": 1.87, "Am": 1.80, "Cm": 1.69,
    "NNA": 0.35,
}


def element_color(sym: str) -> str:
    return ELEMENT_COLORS.get(sym, "#FF69B4")


def covalent_radius(sym: str) -> float:
    return COVALENT_RADII.get(sym, 1.5)


def app_icon() -> QIcon:
    icon = QIcon()
    for n in (32, 64, 128, 256, 512):
        p = RESOURCES / f"catrina_{n}.png"
        if p.exists():
            icon.addFile(str(p))
    return icon


def style_sheet(c: dict) -> str:
    CHECK = (RESOURCES / "check.svg").as_posix()
    return f"""
QWidget {{ background: {c['bg0']}; color: {c['text']}; font-size: 10pt; }}
QMainWindow::separator {{ background: {c['border']}; width: 1px; height: 1px; }}
QMenuBar {{ background: {c['bg1']}; border-bottom: 1px solid {c['border']}; padding: 2px; }}
QMenuBar::item {{ padding: 5px 12px; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {c['bg3']}; }}
QMenu {{ background: {c['bg1']}; border: 1px solid {c['border']}; padding: 6px; }}
QMenu::item {{ padding: 6px 26px 6px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c['bg3']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 5px 8px; }}
QToolBar {{ background: {c['bg1']}; border: none; border-bottom: 1px solid {c['border']}; spacing: 4px; padding: 4px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 6px 10px; }}
QToolButton:hover {{ background: {c['bg3']}; border-color: {c['border']}; }}
QToolButton:checked {{ background: {c['bg3']}; border-color: {c['accent']}; }}
QPushButton {{ background: {c['bg2']}; border: 1px solid {c['border']}; border-radius: 8px; padding: 7px 16px; }}
QPushButton:hover {{ border-color: {c['accent']}; }}
QPushButton:pressed {{ background: {c['bg3']}; }}
QPushButton:disabled {{ color: {c['muted']}; border-color: {c['bg3']}; }}
QPushButton[role="primary"] {{ background: {c['accent']}; color: #1A1206; border: none; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: {c['accent2']}; color: white; }}
QPushButton[role="primary"]:disabled {{ background: {c['bg3']}; color: {c['muted']}; }}
QPushButton[role="danger"] {{ border-color: {c['error']}; color: {c['error']}; }}
QPushButton[role="danger"]:disabled {{ border-color: {c['bg3']}; color: {c['muted']}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QListWidget, QTreeWidget, QTableWidget {{
    background: {c['bg2']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 4px 6px;
    selection-background-color: {c['accent']}; selection-color: #1A1206; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {c['accent']}; }}
QComboBox QAbstractItemView {{ background: {c['bg1']}; border: 1px solid {c['border']}; selection-background-color: {c['bg3']}; selection-color: {c['text']}; }}
QHeaderView::section {{ background: {c['bg1']}; color: {c['muted']}; border: none; border-bottom: 1px solid {c['border']}; padding: 5px; font-weight: 600; }}
QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 8px; top: -1px; background: {c['bg1']}; }}
QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 8px 16px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c['text']}; border-bottom: 2px solid {c['accent']}; }}
QTabBar::tab:hover {{ color: {c['text']}; }}
QGroupBox {{ border: 1px solid {c['border']}; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px; background: {c['bg1']}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {c['accent']}; font-weight: 600; }}
QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {c['muted']}; border-radius: 4px; background: {c['bg2']}; }}
QCheckBox::indicator:hover {{ border-color: {c['accent']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: url({CHECK}); }}
QCheckBox::indicator:disabled {{ border-color: {c['bg3']}; }}
QListWidget::indicator, QTreeView::indicator {{ width: 14px; height: 14px; border: 1px solid {c['muted']}; border-radius: 4px; background: {c['bg1']}; }}
QListWidget::indicator:checked, QTreeView::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: url({CHECK}); }}
QTreeView::indicator:hover, QListWidget::indicator:hover {{ border-color: {c['accent']}; }}
QLabel {{ background: transparent; }}
QLabel[role="muted"] {{ color: {c['muted']}; }}
QLabel[role="title"] {{ font-size: 20pt; font-weight: 700; }}
QLabel[role="subtitle"] {{ color: {c['accent']}; font-size: 11pt; font-weight: 600; }}
QLabel[role="hint"] {{ color: {c['muted']}; font-size: 9pt; }}
QProgressBar {{ background: {c['bg2']}; border: 1px solid {c['border']}; border-radius: 6px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {c['accent']}, stop:1 {c['accent2']}); border-radius: 5px; }}
QStatusBar {{ background: {c['bg1']}; border-top: 1px solid {c['border']}; color: {c['muted']}; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {c['bg1']}; padding: 6px; border-bottom: 1px solid {c['border']}; }}
QScrollBar:vertical {{ background: {c['bg0']}; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {c['bg3']}; border-radius: 5px; min-height: 30px; }}
QScrollBar:horizontal {{ background: {c['bg0']}; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {c['bg3']}; border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QToolTip {{ background: {c['bg1']}; color: {c['text']}; border: 1px solid {c['accent']}; padding: 6px; border-radius: 6px; }}
QSplitter::handle {{ background: {c['border']}; }}
QSlider::groove:horizontal {{ height: 4px; background: {c['bg3']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {c['accent']}; width: 14px; margin: -6px 0; border-radius: 7px; }}
"""


def apply_theme(app, mode: str = "dark") -> dict:
    c = LIGHT if mode == "light" else DARK
    app.setStyle("Fusion")
    pal = QPalette()
    for role, key in ((QPalette.Window, "bg0"), (QPalette.Base, "bg2"), (QPalette.AlternateBase, "bg1"),
                      (QPalette.Button, "bg2"), (QPalette.ToolTipBase, "bg1")):
        pal.setColor(role, QColor(c[key]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText, QPalette.ToolTipText):
        pal.setColor(role, QColor(c["text"]))
    pal.setColor(QPalette.Highlight, QColor(c["accent"]))
    pal.setColor(QPalette.HighlightedText, QColor("#1A1206"))
    pal.setColor(QPalette.PlaceholderText, QColor(c["muted"]))
    app.setPalette(pal)
    f = QFont()
    f.setFamilies(["Inter", "Segoe UI", "Noto Sans", "DejaVu Sans", "Sans Serif"])
    f.setPointSize(10)
    app.setFont(f)
    app.setStyleSheet(style_sheet(c))
    app.setProperty("catrina_colors", c)
    return c


def colors(app=None) -> dict:
    from PySide6.QtWidgets import QApplication
    app = app or QApplication.instance()
    c = app.property("catrina_colors") if app is not None else None
    return c if isinstance(c, dict) else DARK


def fret_band(height=14, colour="#9B1B30", ground=None):
    """A QLabel that repeats the xicalcoliuhqui of the .log (catrina.log_beauty._FRET_PIXELS) across its width:
    the stepped fret of Mitla and El Tajín, the same tile as the manual and the HTML report."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QBrush, QPainter, QPixmap
    from PySide6.QtWidgets import QLabel

    from catrina.log_beauty import _FRET_PIXELS as P
    px = max(1, height // (len(P) + 2))
    tile = QPixmap(len(P[0]) * px, height)
    tile.fill(QColor(ground) if ground else Qt.transparent)
    p = QPainter(tile)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(colour))
    y0 = (height - len(P) * px) // 2
    for y, row in enumerate(P):
        for x, c in enumerate(row):
            if c == "#":
                p.drawRect(x * px, y0 + y * px, px, px)
    p.end()

    class _Band(QLabel):
        def paintEvent(self, _e):
            q = QPainter(self)
            q.fillRect(self.rect(), QBrush(tile))
            q.end()

    w = _Band()
    w.setFixedHeight(height)
    w.setAccessibleName("ornament: xicalcoliuhqui (stepped fret)")
    return w
