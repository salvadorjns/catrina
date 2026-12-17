"""Calaveritas of the splash screen and the database of Mexican scientists."""
import os
import xml.etree.ElementTree as ET

import pytest

from catrina.gui import calavera as C
from catrina.gui.cientificas_mx import scientists


def test_database_has_at_least_500_unique_scientists():
    s = scientists()
    assert len(s) >= 500
    names = [x["name"] for x in s]
    assert len(names) == len(set(names))
    assert all(x["source"] in C.SOURCES and x["field"] and x["note"] for x in s)
    assert sum(x["source"] == "P" for x in s) >= 150          # Premio Nacional de Ciencias winners


def test_every_flavour_crown_and_eye_colour_draws_valid_svg():
    for i in range(max(len(C.FLAVORS), len(C.CROWNS), len(C.EYES))):
        v = C.Variant(i % len(C.FLAVORS), i % len(C.EYES), i % len(C.CROWNS), C.FLOWERS[i % 8], C.ICING[i % 8],
                      i, {})
        ET.fromstring(C.svg(v))


def test_parade_changes_flavour_and_crown_and_never_repeats_a_name_early():
    p = C.Parade(seed=1)
    vs = [p.next() for _ in range(len(p.people))]
    assert len({v.scientist["name"] for v in vs}) == len(p.people)
    for a, b in zip(vs, vs[1:]):
        assert a.flavor != b.flavor and a.crown != b.crown


@pytest.mark.skipif(os.environ.get("QT_QPA_PLATFORM") != "offscreen", reason="needs QT_QPA_PLATFORM=offscreen")
def test_splash_and_gallery_render():
    pytest.importorskip("PySide6.QtSvg")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    img = C.render(C.Parade(2).next(), 128)
    assert not img.isNull()
    s = C.CalaveraSplash(None, "CATRINA", "test", min_ms=0, seed=3)
    s.show()
    s.stage.advance()
    app.processEvents()
    shown = []
    s.finish_when_ready(object(), lambda: shown.append(1))
    s._poll()
    assert shown == [1]
    g = C.gallery()
    g.search.setText("Molina")
    assert any(not g.list.isRowHidden(i) for i in range(g.list.count()))
