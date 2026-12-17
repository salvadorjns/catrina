"""Screenshots of the Calculate hub, one of its forms, the calaveritas splash and gallery for the manual
(docs/figures/19_*.png ... 22_*.png), offscreen."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from catrina.gui import theme  # noqa: E402
c = theme.apply_theme(app, os.environ.get("CATRINA_THEME", "light"))
from catrina.gui.calavera import CalaveraSplash, Parade, gallery, render, Variant, FLAVORS, CROWNS, EYES  # noqa
from catrina.gui.calculations_hub import CalculationsHub  # noqa: E402

FIG = ROOT / "docs" / "figures"


def settle():
    for _ in range(20):
        app.processEvents()


h = CalculationsHub(base=Path(tempfile.mkdtemp()) / "runs")
h.resize(1400, 900)
h.show()
settle()
h.grab().save(str(FIG / "19_calculate_hub.png"))
h.open_calc("iqa-scf")
h.fill_example()
h.more.setChecked(True)
settle()
h.grab().save(str(FIG / "20_calculate_form.png"))

dark = {"bg0": "#14121C", "bg1": "#221E33", "text": "#F4F0FF", "muted": "#A9A3BF", "accent": "#FF8A1F"}
s = CalaveraSplash(dark, "CATRINA", "Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis",
                   seed=11)
s.show()
s.stage.advance()
s.stage.t = 1.0
s.showMessage("Loading the 3D viewer…")
settle()
s.grab().save(str(FIG / "21_calaveritas_splash.png"))
s.close()

# a sheet of calaveritas: every flavour, rotating crowns and eye colours
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
n = len(FLAVORS)
cols, side = 6, 220
img = QImage(cols * side, ((n + cols - 1) // cols) * side, QImage.Format_ARGB32)
img.fill(QColor("#221E33"))
p = QPainter(img)
for k in range(n):
    v = Variant(k, (k * 5) % len(EYES), k % len(CROWNS), "#E4007C", "#00A6A6", k, {})
    p.drawImage((k % cols) * side, (k // cols) * side, render(v, side))
p.end()
img.save(str(FIG / "22_calaveritas_sheet.png"))
print("ok")
