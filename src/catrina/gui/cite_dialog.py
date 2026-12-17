"""Help ▸ How to cite CATRINA: the reference as APA text or BibTeX (LaTeX), ready to copy or save."""
from __future__ import annotations

from PySide6.QtCore import QMimeData
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from catrina import citation


class CiteDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("How to cite CATRINA")
        self.resize(760, 520)
        v = QVBoxLayout(self)
        lab = QLabel("If you publish results obtained with CATRINA, please cite the CATRINA paper and the programs "
                     "it is built on. Choose the format, then <b>Copy</b>.")
        lab.setWordWrap(True)
        v.addWidget(lab)
        tabs = QTabWidget()
        mono = QFont("DejaVu Sans Mono"); mono.setStyleHint(QFont.Monospace); mono.setPointSize(9)
        for name, text, is_code in (("APA (Word, Google Docs…)", citation.apa(), False),
                                    ("BibTeX (LaTeX)", citation.bibtex(), True),
                                    ("Also cite (APA)", "\n\n".join(citation.apa_also()), False),
                                    ("Also cite (BibTeX)", citation.bibtex(True), True)):
            w = QWidget(); wl = QVBoxLayout(w)
            ed = QPlainTextEdit(text); ed.setReadOnly(True)
            if is_code:
                ed.setFont(mono)
            wl.addWidget(ed, 1)
            h = QHBoxLayout()
            b = QPushButton("Copy"); b.setProperty("role", "primary")
            html = citation.apa_html() if name.startswith("APA") else None
            b.clicked.connect(lambda _=False, t=text, h=html: self._copy(t, h))
            h.addStretch(1); h.addWidget(b)
            if is_code:
                sb = QPushButton("Save as .bib…")
                sb.clicked.connect(lambda _=False, t=text: self._save(t))
                h.addWidget(sb)
            wl.addLayout(h)
            tabs.addTab(w, name)
        v.addWidget(tabs, 1)
        close = QPushButton("Close"); close.clicked.connect(self.accept)
        h = QHBoxLayout(); h.addStretch(1); h.addWidget(close)
        v.addLayout(h)

    @staticmethod
    def _copy(text, html=None):
        md = QMimeData()
        md.setText(text)
        if html:
            md.setHtml(html)          # Word, LibreOffice and Google Docs paste the italics
        QGuiApplication.clipboard().setMimeData(md)

    def _save(self, text):
        fn, _ = QFileDialog.getSaveFileName(self, "Save BibTeX", "catrina.bib", "BibTeX (*.bib)")
        if fn:
            with open(fn, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
