"""Screenshot of the examples gallery for the manual (docs/figures/18_examples_gallery.png), offscreen."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from catrina.gui import theme  # noqa: E402
theme.apply_theme(app, os.environ.get("CATRINA_THEME", "light"))
from catrina.gui.examples_dialog import ExamplesDialog  # noqa: E402

d = ExamplesDialog()
d.resize(1400, 900)
d.select(sys.argv[1] if len(sys.argv) > 1 else "iqa-qtaim")
d.out_tabs.setCurrentIndex(1)
d.show()
for _ in range(20):
    app.processEvents()
out = ROOT / "docs" / "figures" / "18_examples_gallery.png"
d.grab().save(str(out))
print(out)
