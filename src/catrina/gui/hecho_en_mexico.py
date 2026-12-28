"""The "Hecho en México" badge of CATRINA: an original typographic design.

It is NOT the official "Hecho en México" distinctive of the Secretaría de Economía (a registered mark whose use
needs an authorization): this badge is drawn for CATRINA, with its own shape (a papel-picado banner with a
cempasúchil), its own lettering and the colours of the interface, and says only where the program was made.
"""
from __future__ import annotations

ROSA = "#E4007C"
CEMPA = "#FF9F1C"
INK = "#1B1726"
VERDE, ROJO = "#006847", "#CE1126"


def svg(width=360, dark=False) -> str:
    """The badge as SVG (aspect 3:1). dark: for dark backgrounds."""
    h = width / 3
    paper = "#1E1B2A" if dark else "#FFFDF8"
    ink = "#F4F0FF" if dark else INK
    s = width / 360.0
    # scalloped (papel picado) top edge
    sc = []
    n = 18
    for i in range(n):
        x0 = 8 + i * (344 / n)
        sc.append(f"Q {x0 + 344 / n / 2:.1f} 2 {x0 + 344 / n:.1f} 12")
    top = "M 8 12 " + " ".join(sc)
    # small holes (papel picado)
    holes = "".join(f'<path d="M {28 + 26 * k} 22 l 4 4 l -4 4 l -4 -4 z" fill="{ROSA}" opacity="0.55"/>'
                    for k in range(12))
    petals = "".join(
        f'<ellipse cx="62" cy="{70 - 17}" rx="7" ry="15" fill="{CEMPA}" stroke="#C85A00" stroke-width="1.2" '
        f'transform="rotate({a} 62 70)"/>' for a in range(0, 360, 30))
    inner = "".join(
        f'<ellipse cx="62" cy="{70 - 9}" rx="4.5" ry="9" fill="#FFC24B" transform="rotate({a + 15} 62 70)"/>'
        for a in range(0, 360, 30))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{h:.0f}" viewBox="0 0 360 120">
<path d="{top} L 352 112 L 8 112 Z" fill="{paper}" stroke="{ROSA}" stroke-width="3"/>
{holes}
<g>{petals}{inner}<circle cx="62" cy="70" r="6" fill="#8A3B12"/></g>
<text x="104" y="62" font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="19" letter-spacing="5"
 fill="{ink}">HECHO EN</text>
<text x="102" y="96" font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="34" font-weight="bold"
 letter-spacing="3" fill="{ROSA}">MÉXICO</text>
<rect x="104" y="103" width="76" height="4" fill="{VERDE}"/><rect x="180" y="103" width="76" height="4"
 fill="#FFFFFF" stroke="#DDD" stroke-width="0.5"/><rect x="256" y="103" width="76" height="4" fill="{ROJO}"/>
</svg>"""


def image(width=240, dark=False):
    """QImage of the badge (needs QtSvg)."""
    from PySide6.QtCore import QByteArray, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    h = int(width / 3)
    img = QImage(width, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(svg(width, dark).encode())).render(p)
    p.end()
    return img


def png(path, width=720, dark=False):
    """Write the badge as PNG (for the manual and the web)."""
    image(width, dark).save(str(path))
    return path
