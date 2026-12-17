"""Toolbar icons drawn from small SVG sources in the colours of the theme."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SVG = {
    "generate": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3" fill="none" stroke="{fg}" '
                'stroke-width="1.7" stroke-linejoin="round"/><path d="M7.5 15h9" stroke="{ac}" stroke-width="1.7"/>'
                '<circle cx="11" cy="18" r="1.1" fill="{ac}"/><circle cx="14" cy="17" r="0.8" fill="{ac}"/>',
    "run": '<path d="M7 4.5v15l12-7.5z" fill="{ac}" stroke="{ac}" stroke-width="1.5" stroke-linejoin="round"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" fill="none" '
            'stroke="{fg}" stroke-width="1.7" stroke-linejoin="round"/>',
    "viewer": '<path d="M6 17L12 7l6 10" fill="none" stroke="{fg}" stroke-width="1.5"/>'
              '<circle cx="12" cy="7" r="3" fill="{ac}"/><circle cx="6" cy="17" r="2.4" fill="{fg}"/>'
              '<circle cx="18" cy="17" r="2.4" fill="{fg}"/><circle cx="9" cy="12" r="1.1" fill="#2FB344"/>'
              '<circle cx="15" cy="12" r="1.1" fill="#2FB344"/>',
    "maps": '<ellipse cx="12" cy="12" rx="9" ry="7" fill="none" stroke="{fg}" stroke-width="1.4"/>'
            '<ellipse cx="12" cy="12" rx="6" ry="4.5" fill="none" stroke="{ac}" stroke-width="1.4"/>'
            '<ellipse cx="12" cy="12" rx="3" ry="2" fill="none" stroke="{a2}" stroke-width="1.4"/>',
    "vectors": '<path d="M12 12C9 9 7 5 6.5 2.5M12 12c-4-1-7.5-.5-9.5 1M12 12c3 2.5 5 5.5 5.5 9M12 12c4 .5 7 2 9 4" '
               'fill="none" stroke="{fg}" stroke-width="1.4" stroke-linecap="round"/>'
               '<path d="M4.6 4.3l1.9-1.8.6 2.6M3.3 11.6l-.8 1.9 2.1.4M16.1 19.6l1.4 1.4.6-2.3M19.4 14.3l1.6 1.7-2.4.4" '
               'fill="none" stroke="{ac}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>'
               '<circle cx="12" cy="12" r="2.3" fill="{a2}"/>',
    "cite": '<path d="M5 4h10l4 4v12H5z" fill="none" stroke="{fg}" stroke-width="1.5" stroke-linejoin="round"/>'
            '<path d="M8 12c0-1.5 1-2.5 2.3-2.7M8 12v3h2.6v-3H8M13 12c0-1.5 1-2.5 2.3-2.7M13 12v3h2.6v-3H13" fill="none" '
            'stroke="{ac}" stroke-width="1.4" stroke-linejoin="round"/>',
    "iso": '<path d="M5 13c0-5 4-8 8-7s6 3 6 7-3 7-7 7-7-2-7-7z" fill="{ac}" fill-opacity="0.35" stroke="{ac}" '
           'stroke-width="1.6"/><circle cx="10" cy="12" r="1.6" fill="{fg}"/><circle cx="14.5" cy="13" r="1.6" fill="{fg}"/>',
    "laplacian": '<circle cx="12" cy="12" r="8" fill="none" stroke="{fg}" stroke-width="1.4" stroke-dasharray="2.5 2"/>'
                 '<circle cx="12" cy="12" r="2" fill="{fg}"/><circle cx="12" cy="4.5" r="1.8" fill="{a2}"/>'
                 '<circle cx="18.5" cy="15.8" r="1.8" fill="{a2}"/><circle cx="5.5" cy="15.8" r="1.8" fill="{cd}"/>',
    "table": '<rect x="3.5" y="4.5" width="17" height="15" rx="1.5" fill="none" stroke="{fg}" stroke-width="1.5"/>'
             '<path d="M3.5 9h17" stroke="{ac}" stroke-width="2"/><path d="M3.5 14h17M9.5 9v10.5M15 9v10.5" '
             'stroke="{fg}" stroke-width="1.1" stroke-opacity="0.7"/>',
    "calc": '<path d="M5 6h14M5 12h14M5 18h14" stroke="{fg}" stroke-width="1.4" stroke-opacity="0.35"/>'
            '<path d="M5 6h12M5 12h8M5 18h4" stroke="{ac}" stroke-width="2.4" stroke-linecap="round"/>',
    "calculate": '<ellipse cx="12" cy="12" rx="9.5" ry="3.8" fill="none" stroke="{fg}" stroke-width="1.4"/>'
                 '<ellipse cx="12" cy="12" rx="9.5" ry="3.8" fill="none" stroke="{fg}" stroke-width="1.4" '
                 'transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="9.5" ry="3.8" fill="none" '
                 'stroke="{fg}" stroke-width="1.4" transform="rotate(-60 12 12)"/>'
                 '<circle cx="12" cy="12" r="2.6" fill="{ac}"/><circle cx="20.6" cy="9.6" r="1.4" fill="{a2}"/>',
    "skull": '<path d="M12 3c-4.6 0-7.6 3-7.6 7.2 0 2.6 1.3 4.4 3 5.4V18c0 1 .8 1.7 1.7 1.7h5.8c1 0 1.7-.8 '
             '1.7-1.7v-2.4c1.7-1 3-2.8 3-5.4C19.6 6 16.6 3 12 3z" fill="none" stroke="{fg}" stroke-width="1.5"/>'
             '<circle cx="9" cy="11" r="1.9" fill="{ac}"/><circle cx="15" cy="11" r="1.9" fill="{ac}"/>'
             '<circle cx="12" cy="6.2" r="1.2" fill="{a2}"/><path d="M10 17.5v1.6M12 17.5v1.8M14 17.5v1.6" '
             'stroke="{fg}" stroke-width="1"/>',
}


def icon(name: str, colors: dict, size: int = 48) -> QIcon:
    body = _SVG[name].format(fg=colors["text"], ac=colors["accent"], a2=colors["accent2"], cd="#00B3C7")
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'
    r = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p)
    p.end()
    return QIcon(QPixmap.fromImage(img))
