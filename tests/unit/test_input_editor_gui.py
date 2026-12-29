"""The card editor of the interface: live check, templates, the three spellings and completion (offscreen Qt)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_templates_all_check(app, tmp_path):
    from catrina.gui import input_editor as E
    w = E.InputEditor(path=None)
    bad = []
    for name, text in E.TEMPLATES:
        w.edit.setPlainText(text)
        if not w.check() and "file" not in w.status.text().lower():      # restart templates name files
            bad.append((name, w.status.text()))
    assert not bad, bad


def test_spelling_switch_keeps_the_commands(app):
    from catrina.gui import input_editor as E
    w = E.InputEditor(path=None)
    w.edit.setPlainText(E.TEMPLATES[2][1])
    assert w.check()
    ref = w.preview.toPlainText().split("# in a terminal")[0]
    for i, key in enumerate(("yaml", "json", "cin")):
        w.syntax.setCurrentIndex([k for _l, k in E.SYNTAXES].index(key))
        assert w._syntax == key
        assert w.check(), w.status.text()
        assert w.preview.toPlainText().split("# in a terminal")[0] == ref, key
    assert "steps" not in w.edit.toPlainText()


def test_error_line_is_marked_and_completion_offers(app):
    from catrina.gui import input_editor as E
    w = E.InputEditor(path=None)
    w.edit.setPlainText("! HF STO-3G\n%qtaimm\nend\n* xyz 0 1\n H 0 0 0\n H 0 0 0.74\n*\n")
    assert not w.check()
    assert "did you mean %qtaim" in w.status.text()
    assert len(w.edit.extraSelections()) == 1
    w.edit.setPlainText("! PBE0 cc-p")
    c = w.edit.textCursor(); c.movePosition(c.MoveOperation.End); w.edit.setTextCursor(c)
    w.edit.offer(force=True)
    words = w.edit.completer.model().stringList()
    assert "cc-pVTZ" in words and all(x.lower().startswith("cc-p") for x in words)
    w.edit._insert("cc-pVTZ")
    assert w.edit.toPlainText() == "! PBE0 cc-pVTZ"
