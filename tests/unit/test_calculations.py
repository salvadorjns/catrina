"""Catalog of calculations behind the Calculate menu and the calculations hub."""
import os
from pathlib import Path

import pytest

from catrina import calculations as K
from catrina import examples as X
from catrina.scf_cli import build_parser


def test_catalog_is_consistent():
    cats = {c[0] for c in K.CATEGORIES}
    for c in K.CALCS:
        assert c.category in cats, c.id
        keys = [f.key for f in c.fields]
        assert len(keys) == len(set(keys)), c.id
        assert not c.example or c.example in X.BY_ID, c.id
        assert c.action or c.program in X.MODULE, c.id
    assert len(K.BY_ID) == len(K.CALCS)


def test_every_category_of_examples_has_calculations():
    used = {c.category for c in K.CALCS}
    assert {k for k, _ in X.CATEGORIES} <= used


def test_scf_options_exist_in_the_program():
    opts = set(K.scf_option_help())
    for c in K.CALCS:
        if c.program != "catrina-scf":
            continue
        for f in c.fields:
            if not f.positional:
                assert f.key in opts, (c.id, f.key)
        for a in c.fixed:
            if a.startswith("--"):
                assert a in opts, (c.id, a)


@pytest.mark.parametrize("cid", [c.id for c in K.CALCS if c.program == "catrina-scf"])
def test_scf_forms_build_commands_the_program_accepts(cid, tmp_path):
    c = K.BY_ID[cid]
    vals = K.defaults(c)
    for f in c.fields:
        if f.kind == "file":
            p = tmp_path / ("mol.xyz" if f.filter == K.STRUCTURES else "w.wfx" if f.filter == K.WAVEFUNCTIONS
                            else "q.pc")
            p.write_text("1\n\nH 0 0 0\n")
            vals[f.key] = str(p)
    assert K.validate(c, vals) == []
    args = K.build_argv(c, vals, folder=tmp_path)
    ns = build_parser().parse_args(args)
    assert ns.outdir == "."


def test_validation_messages(tmp_path):
    c = K.BY_ID["env-charges"]
    errs = K.validate(c, K.defaults(c))
    assert any("Molecule: required" in e for e in errs)
    assert any("Point charges: required" in e for e in errs)
    bad = tmp_path / "x.txt"
    bad.write_text("")
    errs = K.validate(c, {"structure": str(bad), "--point-charges": str(bad)})
    assert any("expected Molecule" in e for e in errs)


def test_hartree_fock_drops_the_functional():
    c = K.BY_ID["scf-energy"]
    v = K.defaults(c) | {"structure": "/x/m.xyz", "--method": "rhf"}
    assert "--xc" not in K.build_argv(c, v)
    v["--method"] = "uks"
    assert "--xc" in K.build_argv(c, v)


def test_smiles_and_copy_rules(tmp_path):
    c = K.BY_ID["scf-smiles"]
    assert K.build_argv(c, K.defaults(c), folder=tmp_path)[0] == "smiles:C=O"
    c = K.BY_ID["tool-plot"]
    v = K.defaults(c) | {"results": [str(tmp_path / "a_scf.json")]}
    a = K.build_argv(c, v, folder=tmp_path)
    assert a[0] == str(tmp_path / "a_scf.json") and "--out" in a
    assert K.inputs_to_copy(c, v) == []


@pytest.mark.skipif(os.environ.get("QT_QPA_PLATFORM") != "offscreen", reason="needs QT_QPA_PLATFORM=offscreen")
def test_hub_opens_every_form_and_fills_examples(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from catrina.gui.calculations_hub import CalculationsHub
    h = CalculationsHub(base=tmp_path)
    h.show()
    app.processEvents()
    assert sum(c.isVisible() for c in h.cards) == len(K.CALCS)
    h.search.setText("hyperfine")
    app.processEvents()
    assert [c.calc.id for c in h.cards if c.isVisible()] == ["dirac-hyperfine"]
    h.search.setText("")
    for c in K.CALCS:
        if c.action:
            continue
        h.open_calc(c.id)
        assert h.stack.currentIndex() == 1
        if c.example and c.program == "catrina-scf":
            h.fill_example()
            assert K.validate(c, h.values()) == [], c.id
            assert h.b_run.isEnabled(), c.id


@pytest.mark.parametrize("cid", ["corr-benchmark", "corr-report"])
def test_benchmark_forms_build_valid_commands(cid, tmp_path):
    from catrina import benchmark
    c = K.BY_ID[cid]
    vals = K.defaults(c)
    assert K.validate(c, vals) == []
    args = K.build_argv(c, vals, folder=tmp_path)
    if cid == "corr-benchmark":
        args = [a for a in args] + ["--dry-run"] if "--dry-run" not in args else args
        args[args.index("--workdir") + 1] = str(tmp_path / "bench")
        assert benchmark.main(args) == 0
        assert (tmp_path / "bench" / "campaign.json").exists()
    else:
        assert args[0] == "--report"


def test_example_round_trip_through_the_form(tmp_path):
    """Every form with a worked example rebuilds the example's command: the options it names keep their values
    and the catrina-scf level after '--' survives (rate, CBS, GA, docking)."""
    import os
    from catrina import calculations as K, examples as X
    for c in K.CALCS:
        ex = X.BY_ID.get(c.example)
        if ex is None or c.program != ex.program:
            continue
        d = tmp_path / c.id
        X.write_inputs(ex, d)
        vals, rest = K.example_values(c, ex.args, d)
        full = {f.key: f.default for f in c.fields}
        full.update(vals)
        argv = [os.path.basename(t) if os.path.isabs(t) else t for t in K.build_argv(c, full, " ".join(rest))]
        want = list(ex.args)
        if "--" in want:
            i = want.index("--")
            assert argv[argv.index("--"):] == want[i:], c.id
            want = want[:i]
        for j, a in enumerate(want):
            if a.startswith("--") and j + 1 < len(want) and not want[j + 1].startswith("--"):
                k = argv.index(a)
                assert argv[k + 1] == want[j + 1], (c.id, a)
            elif a.startswith("--"):
                assert a in argv, (c.id, a)
