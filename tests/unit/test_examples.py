"""Worked-examples catalog: consistency, coverage of the catrina-scf options, inputs, and the GUI gallery."""
import shlex

import pytest

from catrina import examples as X
from catrina import scf_cli

# options that are explained in the generated option reference instead of a separate example
REFERENCE_ONLY = {"--help", "--charge", "--conv", "--max-iter", "--grid-level", "--point-nucleus",
                  "--nuclear-mass-numbers", "--eps", "--auxbasis", "--fde-charge", "--fde-kinetic", "--fde-xc",
                  "--iqa-cas", "--outdir", "--thermostat", "--cores", "--ram", "--corr-roots", "--dmrg-bond-dim", "--symmetry-number",
                  "--no-wavefunction-files", "--render-background", "--render-no-caption"}


def test_ids_unique_and_categories():
    ids = [e.id for e in X.EXAMPLES]
    assert len(ids) == len(set(ids))
    cats = {k for k, _ in X.CATEGORIES}
    assert {e.category for e in X.EXAMPLES} == cats
    for e in X.EXAMPLES:
        assert e.program in X.MODULE
        assert all(f in X.FILES for f in e.files)
        assert all(n in X.BY_ID for n in e.needs)
        assert e.computes and e.read


def test_every_scf_option_has_an_example_or_reference_entry():
    p = scf_cli.build_parser()
    options = {s for a in p._actions for s in a.option_strings if s.startswith("--")}
    used = {t for e in X.EXAMPLES if e.program == "catrina-scf" for t in e.args if t.startswith("--")}
    missing = options - used - REFERENCE_ONLY
    assert not missing, f"options without a worked example: {sorted(missing)}"


def test_scf_examples_parse():
    p = scf_cli.build_parser()
    for e in X.EXAMPLES:
        if e.program == "catrina-scf":
            p.parse_args(list(e.args))


def test_inputs_are_valid(tmp_path):
    for name, text in X.FILES.items():
        if name.endswith(".xyz"):
            lines = text.strip().splitlines()
            assert int(lines[0]) == len(lines) - 2, name
    e = X.BY_ID["fde-dimer"]
    X.write_inputs(e, tmp_path)
    assert (tmp_path / "water_b.xyz").exists()


def test_cli_list_and_show(capsys):
    assert X.main(["list"]) == 0
    assert X.main(["show", "iqa-qtaim"]) == 0
    out = capsys.readouterr().out
    assert "catrina-scf h2o.xyz" in out and "How to read" in out


def test_run_one_example(tmp_path):
    rc, text = X.run(X.BY_ID["rhf-water"], tmp_path)
    assert rc == 0 and "converged=True" in text
    assert (tmp_path / "h2o_rhf_scf.json").exists()


def test_gallery_dialog(tmp_path):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from catrina.gui.examples_dialog import ExamplesDialog
    d = ExamplesDialog(base=tmp_path)
    for e in X.EXAMPLES:
        assert d.select(e.id)
        assert d.cmd.text() == e.command
        assert d.argv()[2] == X.MODULE[e.program]
    d.select("iqa-qtaim")
    mol = tmp_path / "my.xyz"
    mol.write_text("2\n\nH 0 0 0\nF 0 0 0.92\n")
    d.use_structure(str(mol))
    assert shlex.split(d.cmd.text())[1] == "my.xyz"
    assert (tmp_path / "iqa-qtaim" / "my.xyz").exists()
    d.close()
    app.processEvents()
