"""The "Hecho en México" badge of CATRINA: an original typographic design.

It is NOT the official "Hecho en México" distinctive of the Secretaría de Economía (a registered mark whose use
needs an authorization): this badge is drawn for CATRINA, with its own shape (a pyramid in talud-tablero under
the sun and a strip of xicalcoliuhqui, the stepped fret of Mitla and El Tajín), its own lettering and the
pigments of the codices, and says only where the program was made.
"""
from __future__ import annotations

GRANA = "#9B1B30"
ORO = "#B8860B"
INK = "#1E1714"
VERDE, ROJO = "#006847", "#CE1126"
ROSA = GRANA                     # kept for callers of the earlier palette


def _fret(x0, y0, width, px, colour):
    """The xicalcoliuhqui strip of the .log (catrina.log_beauty._FRET_PIXELS), as SVG rectangles."""
    from catrina.log_beauty import _FRET_PIXELS as P
    out, tile = [], len(P[0]) * px
    k = 0
    while k * tile < width:
        for y, row in enumerate(P):
            for x, c in enumerate(row):
                if c == "#" and k * tile + (x + 1) * px <= width:
                    out.append(f'<rect x="{x0 + k * tile + x * px:.2f}" y="{y0 + y * px:.2f}" width="{px:.2f}" '
                               f'height="{px:.2f}"/>')
        k += 1
    return f'<g fill="{colour}">{"".join(out)}</g>'


def _pyramid(cx, base, scale, colour):
    """A pyramid in talud-tablero: four bodies with framed panels, a stairway and a temple."""
    parts = []
    for k, w in enumerate((4.0, 3.25, 2.55, 1.9)):
        y = base - k * 0.62 * scale
        parts.append(f'<path d="M {cx - w * scale:.1f} {y:.1f} L {cx + w * scale:.1f} {y:.1f} '
                     f'L {cx + (w - 0.22) * scale:.1f} {y - 0.24 * scale:.1f} L {cx - (w - 0.22) * scale:.1f} '
                     f'{y - 0.24 * scale:.1f} Z" fill="{colour}" opacity="0.82"/>')
        parts.append(f'<rect x="{cx - (w - 0.22) * scale:.1f}" y="{y - 0.62 * scale:.1f}" '
                     f'width="{2 * (w - 0.22) * scale:.1f}" height="{0.38 * scale:.1f}" fill="{colour}"/>')
    parts.append(f'<rect x="{cx - 0.5 * scale:.1f}" y="{base - 2.48 * scale:.1f}" width="{scale:.1f}" '
                 f'height="{2.48 * scale:.1f}" fill="{INK}" opacity="0.8"/>')
    parts.append(f'<rect x="{cx - 1.0 * scale:.1f}" y="{base - 3.25 * scale:.1f}" width="{2 * scale:.1f}" '
                 f'height="{0.77 * scale:.1f}" fill="{colour}"/>')
    return "".join(parts)


def _sun(cx, cy, r, colour):
    import math
    rays = "".join(
        f'<path d="M {cx + r * 0.98 * math.cos(a - 0.18):.1f} {cy + r * 0.98 * math.sin(a - 0.18):.1f} '
        f'L {cx + r * 1.48 * math.cos(a):.1f} {cy + r * 1.48 * math.sin(a):.1f} '
        f'L {cx + r * 0.98 * math.cos(a + 0.18):.1f} {cy + r * 0.98 * math.sin(a + 0.18):.1f} Z"/>'
        for a in (k * math.pi / 8 for k in range(16)))
    return f'<g fill="{colour}">{rays}<circle cx="{cx}" cy="{cy}" r="{r}"/></g>'


def svg(width=360, dark=False) -> str:
    """The badge as SVG (aspect 3:1): a pyramid in talud-tablero under the sun, a strip of xicalcoliuhqui and
    the words. dark: for dark backgrounds."""
    h = width / 3
    paper = "#2A201B" if dark else "#FBF6EA"
    ink = "#F3E6CC" if dark else INK
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{h:.0f}" viewBox="0 0 360 120">
<rect x="4" y="4" width="352" height="112" fill="{paper}" stroke="{GRANA}" stroke-width="3"/>
{_fret(8, 9, 344, 2.2, GRANA)}
{_sun(58, 52, 11, ORO)}
{_pyramid(58, 108, 9.5, GRANA)}
<text x="104" y="66" font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="19" letter-spacing="5"
 fill="{ink}">HECHO EN</text>
<text x="102" y="98" font-family="DejaVu Sans, Helvetica, Arial, sans-serif" font-size="34" font-weight="bold"
 letter-spacing="3" fill="{GRANA if not dark else '#E0B44C'}">MÉXICO</text>
<rect x="104" y="104" width="76" height="4" fill="{VERDE}"/><rect x="180" y="104" width="76" height="4"
 fill="#FFFFFF" stroke="#DDD" stroke-width="0.5"/><rect x="256" y="104" width="76" height="4" fill="{ROJO}"/>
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
