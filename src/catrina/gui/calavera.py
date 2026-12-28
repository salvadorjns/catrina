"""Calaveritas: the animated CATRINA splash screen and its gallery.

Every calaverita is drawn from the CATRINA logo as a parametric SVG: a flavour (sugar, chocolate, amaranth...),
an eye colour, a crown or flower arrangement, a forehead flower and the icing colour of the cheek swirls.
Below each one the splash shows the name of a Mexican scientist (``cientificas_mx``), as the names written
on the sugar skulls of the Día de Muertos.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from catrina.gui.cientificas_mx import scientists

# flavour: label, (light, dark) skull gradient, outline, sprinkles (colours) or None, sprinkle name
FLAVORS = [
    ("Sugar (azúcar)", ("#FFFDF8", "#EDE3D1"), "#2B2B3A", None, ""),
    ("Dark chocolate", ("#8A5A3B", "#4A2A18"), "#24110A", ("#F3E3C3",), "cream drops"),
    ("Milk chocolate", ("#B9825A", "#7A4A2C"), "#3A1E10", ("#FFFFFF", "#F2C14E"), "sprinkles"),
    ("White chocolate", ("#FFF8E6", "#F0DDAE"), "#5A3E22", ("#8A5A3B",), "cocoa nibs"),
    ("Amaranth (alegría)", ("#EED7A2", "#C99A55"), "#5A3B14", ("#FFF3D6", "#A8742E"), "puffed amaranth"),
    ("Tamarind with chile", ("#A0562F", "#6B2E12"), "#2E1005", ("#E53935", "#FF7043"), "chile powder"),
    ("Pumpkin seed (pepita)", ("#C4D38A", "#7E934A"), "#2F3A12", ("#E9F2C2",), "seeds"),
    ("Strawberry", ("#FFD0E0", "#F48FB1"), "#7A1E44", ("#FFFFFF", "#C2185B"), "sugar crystals"),
    ("Marzipan (mazapán)", ("#F6E2B6", "#D9B072"), "#5C3D12", None, ""),
    ("Cajeta", ("#E2A55C", "#A8621E"), "#3E2208", ("#FFE8C2",), "milk caramel drops"),
    ("Coconut", ("#FFFFFF", "#ECE6DA"), "#3B3B46", ("#D8CFC0", "#FFFFFF"), "coconut flakes"),
    ("Mango with chile", ("#FFD25A", "#F28C28"), "#5A2A05", ("#D32F2F",), "chile"),
    ("Hibiscus (jamaica)", ("#E0557F", "#8E1446"), "#3A0418", ("#FFD1E0",), "sugar"),
    ("Horchata", ("#FAF1E0", "#E2D0B0"), "#4B3A26", ("#9C6B3A",), "cinnamon"),
    ("Lime", ("#EAF7B0", "#B5D45A"), "#2E4210", ("#FFFFFF",), "zest"),
    ("Mint", ("#D8F5E8", "#88D4B4"), "#174A36", ("#FFFFFF", "#2E7D5B"), "chips"),
    ("Blackberry", ("#B68BD6", "#5E2C86"), "#24083A", ("#E9D5FF",), "sugar"),
    ("Café de olla", ("#C79A70", "#7B5232"), "#2C1A0D", ("#3A2414", "#F0D9B5"), "piloncillo"),
]

# eyes: label, light, dark
EYES = [
    ("sapphire", "#5B5BD6", "#1F1F5C"), ("emerald", "#3DDC97", "#0B6B44"), ("ruby", "#FF5C7A", "#8A0F2B"),
    ("amber", "#FFC24B", "#A35F00"), ("turquoise", "#45D6E0", "#0B6E78"), ("amethyst", "#B57BFF", "#4A1C8C"),
    ("jade", "#7BD389", "#1F6B3A"), ("obsidian", "#6B6B7B", "#111118"), ("gold", "#FFE07A", "#B8860B"),
    ("rosa mexicano", "#FF4FA8", "#9C0057"), ("cobalt", "#4F8BFF", "#0D2B80"), ("copper", "#F2A06B", "#8A3B12"),
]

# crown arrangements
CROWNS = ["cempasúchil", "roses", "golden crown", "dahlias", "mixed flowers", "monarch butterflies",
          "papel picado", "bougainvillea"]

FLOWERS = ["#E4007C", "#FF6F00", "#7B1FA2", "#00A6A6", "#FFD23F", "#E53935", "#1E88E5", "#43A047"]
ICING = ["#E4007C", "#00A6A6", "#7B1FA2", "#FF6F00", "#1E88E5", "#43A047", "#E53935", "#FFD23F"]


@dataclass
class Variant:
    flavor: int
    eyes: int
    crown: int
    flower: str
    icing: str
    seed: int
    scientist: dict

    @property
    def description(self) -> str:
        return (f"{FLAVORS[self.flavor][0]} calaverita · {EYES[self.eyes][0]} eyes · "
                f"{CROWNS[self.crown]}")


def _petals(n, rx, ry, dist, spread, fill, stroke, sw=3):
    out = []
    for i in range(n):
        a = -spread + 2 * spread * i / max(n - 1, 1)
        out.append(f'<ellipse cx="0" cy="{-dist}" rx="{rx}" ry="{ry}" transform="rotate({a:.1f})" '
                   f'fill="{fill[i % len(fill)]}" stroke="{stroke}" stroke-width="{sw}"/>')
    return "".join(out)


def _crown_svg(kind: str, rng: random.Random) -> str:
    if kind == "cempasúchil":
        body = _petals(5, 30, 58, 92, 66, ["url(#petal)"], "#B4470A")
        return f'<g transform="translate(256 168)">{body}</g>'
    if kind == "mixed flowers":
        cols = rng.sample(["#FF8F00", "#E4007C", "#7B1FA2", "#FFD23F", "#E53935", "#00A6A6", "#1E88E5"], 5)
        body = _petals(5, 30, 56, 92, 66, cols, "#3A2A1E")
        return f'<g transform="translate(256 168)">{body}</g>'
    if kind == "dahlias":
        col = rng.choice(["#C2185B", "#7B1FA2", "#E53935", "#FF6F00"])
        body = _petals(11, 13, 50, 96, 80, [col, "#FFFFFF"], "#3A1A2A", 2)
        return f'<g transform="translate(256 168)">{body}<circle cy="-120" r="0"/></g>'
    if kind == "roses":
        out = []
        for i, a in enumerate((-62, -31, 0, 31, 62)):
            r = math.radians(a)
            x, y = 256 + 128 * math.sin(r), 168 - 96 * math.cos(r)
            col = ["#D81B60", "#E53935", "#F06292", "#C2185B", "#FF5252"][(i + rng.randrange(5)) % 5]
            out.append(f'<ellipse cx="{x - 26:.1f}" cy="{y + 14:.1f}" rx="18" ry="9" fill="#2E7D32" '
                       f'transform="rotate(-30 {x - 26:.1f} {y + 14:.1f})"/>'
                       f'<ellipse cx="{x + 26:.1f}" cy="{y + 14:.1f}" rx="18" ry="9" fill="#388E3C" '
                       f'transform="rotate(30 {x + 26:.1f} {y + 14:.1f})"/>'
                       f'<circle cx="{x:.1f}" cy="{y:.1f}" r="30" fill="{col}" stroke="#6A0F2E" stroke-width="3"/>'
                       f'<path d="M{x:.1f} {y:.1f} m-4 0 a4 4 0 1 1 8 0 a9 9 0 1 1 -16 0 a14 14 0 1 1 26 2 '
                       f'a19 19 0 1 1 -34 -2" fill="none" stroke="#6A0F2E" stroke-width="3" stroke-linecap="round"/>')
        return "".join(out)
    if kind == "golden crown":
        gems = rng.sample(["#E4007C", "#1E88E5", "#43A047", "#E53935", "#7B1FA2"], 3)
        return ('<path d="M150 118 L132 30 L190 74 L222 6 L256 62 L290 6 L322 74 L380 30 L362 118 Z" '
                'fill="url(#gold)" stroke="#7A5A00" stroke-width="5" stroke-linejoin="round"/>'
                '<rect x="150" y="104" width="212" height="22" rx="8" fill="url(#gold)" stroke="#7A5A00" stroke-width="4"/>'
                f'<circle cx="256" cy="80" r="13" fill="{gems[0]}" stroke="#FFF3B0" stroke-width="3"/>'
                f'<circle cx="190" cy="94" r="10" fill="{gems[1]}" stroke="#FFF3B0" stroke-width="3"/>'
                f'<circle cx="322" cy="94" r="10" fill="{gems[2]}" stroke="#FFF3B0" stroke-width="3"/>'
                '<circle cx="132" cy="30" r="8" fill="#FFF3B0"/><circle cx="222" cy="6" r="8" fill="#FFF3B0"/>'
                '<circle cx="290" cy="6" r="8" fill="#FFF3B0"/><circle cx="380" cy="30" r="8" fill="#FFF3B0"/>')
    if kind == "monarch butterflies":
        out = []
        for (x, y, s, a) in ((256, 30, 1.5, 0), (132, 92, 1.15, -28), (380, 92, 1.15, 28)):
            out.append(f'<g transform="translate({x} {y}) rotate({a}) scale({s})">'
                       '<path d="M0 0 C-20 -46 -70 -40 -62 -6 C-58 14 -24 12 0 0 Z" fill="#FF8F00" stroke="#1A1A1A" stroke-width="5"/>'
                       '<path d="M0 0 C20 -46 70 -40 62 -6 C58 14 24 12 0 0 Z" fill="#FF8F00" stroke="#1A1A1A" stroke-width="5"/>'
                       '<path d="M0 2 C-16 8 -46 18 -36 40 C-24 52 -8 30 0 2 Z" fill="#F57C00" stroke="#1A1A1A" stroke-width="5"/>'
                       '<path d="M0 2 C16 8 46 18 36 40 C24 52 8 30 0 2 Z" fill="#F57C00" stroke="#1A1A1A" stroke-width="5"/>'
                       '<path d="M-8 -6 L-40 -24 M8 -6 L40 -24 M-6 6 L-28 28 M6 6 L28 28" stroke="#1A1A1A" stroke-width="3"/>'
                       '<ellipse rx="5" ry="22" cy="4" fill="#1A1A1A"/>'
                       '<circle cx="-50" cy="-12" r="3" fill="#FFF"/><circle cx="50" cy="-12" r="3" fill="#FFF"/>'
                       '</g>')
        return "".join(out)
    if kind == "papel picado":
        cols = ["#E4007C", "#FF8F00", "#00A6A6", "#7B1FA2", "#43A047", "#FFD23F"]
        rng.shuffle(cols)
        out = ['<path d="M40 34 Q256 74 472 34" fill="none" stroke="#5A4632" stroke-width="3"/>']
        for i in range(6):
            x0 = 52 + i * 70
            y0 = 34 + 40 * math.sin(math.pi * (x0 + 30 - 40) / 432) * 0.9
            out.append(f'<g transform="translate({x0} {y0:.1f})"><path d="M0 0 H60 V54 L52 62 L44 54 L36 62 L30 56 '
                       f'L24 62 L16 54 L8 62 L0 54 Z" fill="{cols[i]}"/>'
                       '<circle cx="30" cy="20" r="8" fill="#FFFFFF" opacity="0.9"/>'
                       '<path d="M12 38 h8 M40 38 h8 M26 42 l4 6 l4 -6" stroke="#FFFFFF" stroke-width="4" '
                       'stroke-linecap="round" opacity="0.9"/></g>')
        return "".join(out)
    if kind == "bougainvillea":
        out = []
        for i in range(14):
            a = -80 + 160 * i / 13
            r = math.radians(a)
            d = 118 + (16 if i % 2 else 0)
            x, y = 256 + d * math.sin(r), 176 - d * 0.82 * math.cos(r)
            col = ["#D500F9", "#E040FB", "#F50057", "#FF4081"][i % 4]
            out.append(f'<g transform="translate({x:.1f} {y:.1f}) rotate({a + rng.uniform(-20, 20):.0f})">'
                       f'<path d="M0 -30 L26 14 L-26 14 Z" fill="{col}" stroke="#5E0B4A" stroke-width="2" '
                       'stroke-linejoin="round"/><circle r="4" cy="2" fill="#FFF59D"/></g>')
        return "".join(out)
    raise ValueError(kind)


def _sprinkles(colors, rng: random.Random, n=70) -> str:
    out = []
    for _ in range(n):
        while True:
            x, y = rng.uniform(110, 402), rng.uniform(110, 400)
            if ((x - 256) / 146) ** 2 + ((y - 244) / 140) ** 2 < 1 and not (338 < y and abs(x - 256) > 90):
                break
        c = rng.choice(colors)
        if rng.random() < 0.5:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rng.uniform(1.8, 3.6):.1f}" fill="{c}" opacity="0.9"/>')
        else:
            a = rng.uniform(0, 180)
            out.append(f'<rect x="{x - 5:.1f}" y="{y - 1.6:.1f}" width="10" height="3.2" rx="1.6" fill="{c}" '
                       f'opacity="0.9" transform="rotate({a:.0f} {x:.1f} {y:.1f})"/>')
    return "".join(out)


def svg(v: Variant) -> str:
    """The SVG text of one calaverita."""
    rng = random.Random(v.seed)
    fl = FLAVORS[v.flavor]
    hi, lo = fl[1]
    ink = fl[2]
    eye = EYES[v.eyes]
    crown = _crown_svg(CROWNS[v.crown], rng)
    head = ("M256 92c-96 0-158 64-158 150 0 54 26 92 62 114v38c0 20 16 36 36 36h120c20 0 36-16 36-36v-38"
            "c36-22 62-60 62-114 0-86-62-150-158-150z")
    sprinkles = f'<g clip-path="url(#headclip)">{_sprinkles(fl[3], rng)}</g>' if fl[3] else ""
    # icing dots around the eyes (a classic sugar-skull decoration)
    dots = "".join(f'<circle cx="{cx + 54 * math.cos(math.radians(a)):.1f}" '
                   f'cy="{254 + 54 * math.sin(math.radians(a)):.1f}" r="4.5" fill="{v.icing}"/>'
                   for cx in (190, 322) for a in range(200, 341, 28))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -26 512 512" width="512" height="512">
<defs>
 <radialGradient id="skull" cx="50%" cy="40%" r="62%"><stop offset="0%" stop-color="{hi}"/><stop offset="100%" stop-color="{lo}"/></radialGradient>
 <radialGradient id="eye" cx="38%" cy="35%" r="70%"><stop offset="0%" stop-color="{eye[1]}"/><stop offset="100%" stop-color="{eye[2]}"/></radialGradient>
 <linearGradient id="petal" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#FFB43C"/><stop offset="100%" stop-color="#F06A0A"/></linearGradient>
 <linearGradient id="gold" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#FFE98A"/><stop offset="100%" stop-color="#D4A017"/></linearGradient>
 <clipPath id="headclip"><path d="{head}"/></clipPath>
</defs>
{crown}
<path d="{head}" fill="url(#skull)" stroke="{ink}" stroke-width="8" stroke-linejoin="round"/>
{sprinkles}
<g transform="translate(256 158)"><g fill="{v.flower}">
 <circle cx="0" cy="-16" r="11"/><circle cx="15" cy="-5" r="11"/><circle cx="9" cy="13" r="11"/>
 <circle cx="-9" cy="13" r="11"/><circle cx="-15" cy="-5" r="11"/></g><circle r="8" fill="#FFD23F"/></g>
{dots}
<path d="M190 254 Q256 232 322 254" fill="none" stroke="#3A2A1E" stroke-width="7" stroke-linecap="round"/>
<circle cx="190" cy="254" r="40" fill="url(#eye)" stroke="{ink}" stroke-width="6"/>
<circle cx="322" cy="254" r="40" fill="url(#eye)" stroke="{ink}" stroke-width="6"/>
<circle cx="178" cy="240" r="10" fill="#FFFFFF" opacity="0.85"/>
<circle cx="310" cy="240" r="10" fill="#FFFFFF" opacity="0.85"/>
<circle cx="256" cy="243" r="11" fill="#2FB344" stroke="#14532D" stroke-width="3"/>
<path d="M256 290c-12 0-22 14-22 26 0 8 10 10 22 2 12 8 22 6 22-2 0-12-10-26-22-26z" fill="{ink}"/>
<path d="M196 368h120" stroke="{ink}" stroke-width="6" stroke-linecap="round"/>
<g stroke="{ink}" stroke-width="5" stroke-linecap="round">
 <path d="M216 352v32"/><path d="M236 352v34"/><path d="M256 352v35"/><path d="M276 352v34"/><path d="M296 352v32"/></g>
<g fill="none" stroke="{v.icing}" stroke-width="5" stroke-linecap="round">
 <path d="M150 312c10-14 30-12 32 2 2 12-14 16-18 6"/><path d="M362 312c-10-14-30-12-32 2-2 12 14 16 18 6"/></g>
</svg>"""


class Parade:
    """An endless, non-repeating sequence of calaveritas, each one honouring a different scientist."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.people = scientists()
        self.rng.shuffle(self.people)
        self.i = 0
        self.last = None

    def next(self) -> Variant:
        r = self.rng
        while True:
            f, e, c = r.randrange(len(FLAVORS)), r.randrange(len(EYES)), r.randrange(len(CROWNS))
            if self.last is None or (f != self.last.flavor and c != self.last.crown):
                break
        v = Variant(f, e, c, r.choice(FLOWERS), r.choice(ICING), r.randrange(1 << 30),
                    self.people[self.i % len(self.people)])
        self.i += 1
        self.last = v
        return v


class Rotation:
    """One scientist per start of the interface: a shuffled order of the whole list, walked one step per launch
    and kept in ~/.config/catrina/splash.json, so that every person appears once before anyone appears again."""

    def __init__(self, path=None):
        import os
        from pathlib import Path
        base = os.environ.get("CATRINA_CONFIG_DIR") or str(Path.home() / ".config" / "catrina")
        self.path = Path(path) if path else Path(base) / "splash.json"

    def _load(self):
        import json
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return {}

    def next(self):
        import json
        people = scientists()
        st = self._load()
        names = [p["name"] for p in people]
        order = st.get("order") or []
        if sorted(order) != sorted(names):                # first launch, or the list changed: a new order
            order = names[:]
            random.Random().shuffle(order)
            st = {"order": order, "index": 0}
        i = int(st.get("index", 0)) % len(order)
        st["index"] = i + 1
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(st, ensure_ascii=False))
        except OSError:
            pass
        by = {p["name"]: p for p in people}
        return by[order[i]]


def single(person=None, seed=None) -> Variant:
    """The calaverita of one launch: the next person of the rotation, with a random design."""
    r = random.Random(seed)
    person = person or Rotation().next()
    return Variant(r.randrange(len(FLAVORS)), r.randrange(len(EYES)), r.randrange(len(CROWNS)),
                   r.choice(FLOWERS), r.choice(ICING), r.randrange(1 << 30), person)


SOURCES = {"P": "Premio Nacional de Ciencias", "E": "emeritus researcher (SNII / institutional page)",
           "W": "biography on Wikipedia", "C": "curated by the CATRINA authors"}


# ----------------------------------------------------------------------------------------------- Qt part

def render(v: Variant, size: int):
    """QImage of a calaverita (needs QtSvg)."""
    from PySide6.QtCore import QByteArray, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(svg(v).encode())).render(p)
    p.end()
    return img


def _widgets():
    from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer, QVariantAnimation, Signal
    from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
    from PySide6.QtWidgets import QWidget

    class CalaveraStage(QWidget):
        """Paints the current calaverita, cross-fading to the next one, with the scientist's name below."""
        changed = Signal(object)

        def __init__(self, parent=None, interval=1700, seed=None, colors=None, title=None, subtitle=None,
                     fixed=None, badge=False):
            super().__init__(parent)
            self.parade = Parade(seed)
            self.fixed = fixed                     # a Variant: show only this one (the splash: one per launch)
            self.badge = None
            if badge:
                try:
                    from catrina.gui import hecho_en_mexico
                    self.badge = hecho_en_mexico.image(300, dark=True)
                except Exception:
                    self.badge = None
            self.c = colors or {"bg0": "#14121C", "bg1": "#1E1B2A", "text": "#F4F0FF", "muted": "#A9A3BF",
                                "accent": "#FF4FA8"}
            self.title, self.subtitle = title, subtitle
            self.message = ""
            self.cur = fixed if fixed is not None else self.parade.next()
            self.prev = None
            self.cache = {}
            self.t = 1.0
            self.shown = 1
            self.anim = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=650)
            self.anim.setEasingCurve(QEasingCurve.InOutCubic)
            self.anim.valueChanged.connect(self._tick)
            self.timer = QTimer(self, interval=interval)
            self.timer.timeout.connect(self.advance)
            self.setMinimumSize(560, 400)
            self.setAccessibleName("Calaverita")

        def start(self):
            if self.fixed is None:
                self.timer.start()

        def stop(self):
            self.timer.stop()

        def _img(self, v):
            side = self._side()
            key = (id(v), side)
            if key not in self.cache:
                if len(self.cache) > 6:
                    self.cache.clear()
                self.cache[key] = render(v, side)
            return self.cache[key]

        def _side(self):
            reserve = 150 if self.title else 110
            return max(120, min(self.width() - 40, self.height() - reserve))

        def advance(self):
            self.prev, self.cur = self.cur, self.parade.next()
            self.shown += 1
            self._img(self.cur)
            self.anim.stop()
            self.anim.start()
            self.setAccessibleDescription(f"{self.cur.description}. {self.cur.scientist['name']}, "
                                          f"{self.cur.scientist['field']}")
            self.changed.emit(self.cur)

        def _tick(self, t):
            self.t = float(t)
            self.update()

        def paintEvent(self, _ev):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            g = QLinearGradient(0, 0, 0, self.height())
            g.setColorAt(0, QColor(self.c["bg1"]))
            g.setColorAt(1, QColor(self.c["bg0"]))
            p.fillRect(self.rect(), g)
            w = self.width()
            top = 12
            if self.title:
                f = QFont(); f.setPointSize(24); f.setBold(True); f.setLetterSpacing(QFont.AbsoluteSpacing, 8)
                p.setFont(f); p.setPen(QColor(self.c["text"]))
                p.drawText(QRectF(0, 8, w, 40), Qt.AlignCenter, self.title)
                if self.subtitle:
                    f2 = QFont(); f2.setPointSize(9)
                    p.setFont(f2); p.setPen(QColor(self.c["accent"]))
                    p.drawText(QRectF(10, 46, w - 20, 20), Qt.AlignCenter, self.subtitle)
                top = 70
            side = self._side() - (top - 12)
            x = (w - side) / 2
            target = QRectF(x, top, side, side)
            if self.prev is not None and self.t < 1.0:
                p.setOpacity(1.0 - self.t)
                p.drawImage(target, self._img(self.prev))
                self._caption(p, self.prev, top + side, 1.0 - self.t)
            p.setOpacity(self.t if self.prev is not None else 1.0)
            p.drawImage(target, self._img(self.cur))
            self._caption(p, self.cur, top + side, self.t if self.prev is not None else 1.0)
            p.setOpacity(1.0)
            if self.badge is not None:
                bw = min(150, int(w * 0.24))
                p.drawImage(QRectF(w - bw - 10, self.height() - bw / 3 - 26, bw, bw / 3), self.badge)
            if self.message:
                f = QFont(); f.setPointSize(8)
                p.setFont(f); p.setPen(QColor(self.c["muted"]))
                p.drawText(QRectF(10, self.height() - 20, w - 20, 18), Qt.AlignCenter, self.message)
            p.end()

        def _caption(self, p, v, y, alpha):
            w = self.width()
            s = v.scientist
            p.setOpacity(alpha)
            if self.fixed is not None:
                f = QFont(); f.setPointSize(8); f.setLetterSpacing(QFont.AbsoluteSpacing, 3)
                p.setFont(f); p.setPen(QColor(self.c["muted"]))
                p.drawText(QRectF(10, y - 14, w - 20, 14), Qt.AlignCenter, "IN HONOUR OF")
            f = QFont(); f.setPointSize(17); f.setBold(True)
            p.setFont(f); p.setPen(QColor(self.c["text"]))
            p.drawText(QRectF(10, y + 2, w - 20, 30), Qt.AlignCenter, s["name"])
            f = QFont(); f.setPointSize(9)
            p.setFont(f); p.setPen(QColor(self.c["accent"]))
            p.drawText(QRectF(10, y + 32, w - 20, 18), Qt.AlignCenter, f"{s['field']} · {s['note']}")
            p.setPen(QPen(QColor(self.c["muted"])))
            p.drawText(QRectF(10, y + 50, w - 20, 18), Qt.AlignCenter, v.description)

        def resizeEvent(self, ev):
            self.cache.clear()
            super().resizeEvent(ev)

    class CalaveraSplash(QWidget):
        """Frameless start-up window. Click (or press any key) to skip once the main window is ready."""

        def __init__(self, colors, title, subtitle, min_ms=4200, seed=None):
            super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
            # one scientist per launch (the next one of the rotation); Help > Calaveritas shows the parade
            try:
                fixed = single(seed=seed)
            except Exception:
                fixed = None
            self.stage = CalaveraStage(self, interval=1400, seed=seed, colors=colors, title=title,
                                       subtitle=subtitle, fixed=fixed, badge=True)
            self.resize(640, 580)
            self.stage.setGeometry(self.rect())
            self.min_ms = min_ms
            self.elapsed = 0
            self.window = None
            self.skip = False
            self.clock = QTimer(self, interval=100)
            self.clock.timeout.connect(self._poll)

        def showMessage(self, text):
            self.stage.message = text
            self.stage.update()

        def show(self):
            scr = self.screen().availableGeometry() if self.screen() else None
            if scr is not None:
                self.move(scr.center() - self.rect().center())
            super().show()
            self.stage.start()
            self.clock.start()

        def finish_when_ready(self, window, show):
            """Show ``window`` (calling ``show()``) after at least ``min_ms`` or when the user clicks."""
            self.window, self._show = window, show
            self.showMessage("Ready — click to start")

        def _poll(self):
            self.elapsed += 100
            if self.window is not None and (self.skip or self.elapsed >= self.min_ms):
                self.clock.stop()
                self.stage.stop()
                self._show()
                self.close()

        def mousePressEvent(self, _ev):
            self.skip = True

        def keyPressEvent(self, _ev):
            self.skip = True

    return CalaveraStage, CalaveraSplash


def CalaveraStage(*a, **k):
    return _widgets()[0](*a, **k)


def CalaveraSplash(*a, **k):
    return _widgets()[1](*a, **k)


class _GalleryFactory:
    @staticmethod
    def make(parent=None, colors=None):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                                       QPushButton, QVBoxLayout)

        dlg = QDialog(parent)
        dlg.setWindowTitle("Calaveritas — Mexican scientists")
        dlg.resize(1040, 680)
        stage = CalaveraStage(dlg, interval=2600, colors=colors)
        left = QVBoxLayout()
        left.addWidget(stage, 1)
        row = QHBoxLayout()
        b_next = QPushButton("Next calaverita")
        b_play = QPushButton("Pause")
        b_play.setCheckable(True)
        row.addWidget(b_next)
        row.addWidget(b_play)
        left.addLayout(row)
        right = QVBoxLayout()
        people = scientists()
        head = QLabel(f"<b>{len(people)} Mexican scientists</b> honoured by the calaveritas. "
                      "Source codes: P = Premio Nacional de Ciencias, E = emeritus (SNII/institution), "
                      "W = Wikipedia biography, C = curated.")
        head.setWordWrap(True)
        search = QLineEdit()
        search.setPlaceholderText("Search by name or field…")
        search.setClearButtonEnabled(True)
        lst = QListWidget()
        for s in sorted(people, key=lambda s: s["name"]):
            it = QListWidgetItem(f"{s['name']} — {s['field']}  [{s['source']}]")
            it.setToolTip(f"{s['note']}\nSource: {SOURCES[s['source']]}")
            it.setData(Qt.UserRole, s)
            lst.addItem(it)
        right.addWidget(head)
        right.addWidget(search)
        right.addWidget(lst, 1)
        lay = QHBoxLayout(dlg)
        lay.addLayout(left, 3)
        lay.addLayout(right, 2)

        def filt(t):
            t = t.lower()
            for i in range(lst.count()):
                it = lst.item(i)
                lst.setRowHidden(i, t not in it.text().lower())

        def pick(it):
            s = it.data(Qt.UserRole)
            v = stage.parade.next()
            v.scientist = s
            stage.prev, stage.cur = stage.cur, v
            stage.anim.stop(); stage.anim.start()

        def play(paused):
            b_play.setText("Play" if paused else "Pause")
            stage.stop() if paused else stage.start()

        search.textChanged.connect(filt)
        lst.itemActivated.connect(pick)
        lst.itemClicked.connect(pick)
        b_next.clicked.connect(stage.advance)
        b_play.toggled.connect(play)
        stage.start()
        dlg.stage, dlg.list, dlg.search = stage, lst, search
        return dlg


def gallery(parent=None, colors=None):
    """Dialog with the animated calaveritas and the searchable list of scientists."""
    return _GalleryFactory.make(parent, colors)
