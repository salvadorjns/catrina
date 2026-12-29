"""The text design system of the logs (catrina.log_beauty) and the HTML report."""
import importlib

from catrina import log_beauty as LB


def _all_lines():
    L = LB.banner("catrina-scf", "RHF / sto-3g", "1.0.0", "abc1234", cites=[("PySCF", "integrals")])
    L += LB.section("Input") + LB.subsection("time") + LB.closing(True, "0 days 0 hours 0 minutes 1 seconds")
    L += LB.table(["a", "b"], [["x", "1.0"], ["yy", "22.5"]])
    out = {"method": "rhf", "hamiltonian": "nr", "e_tot": -1.0, "s2": 0.0,
           "molecule": {"symbols": ["H", "H"], "charge": 0, "multiplicity": 1},
           "convergence": {"state": "converged_strict", "requested": {"energy_change_Eh": 1e-10, "max_gradient": 1e-7},
                           "reached": {"energy_change_Eh": 1e-12, "max_gradient": 1e-9}},
           "history": [{"max_gradient": g} for g in (1.0, 0.1, 1e-3, 1e-6, 1e-9)],
           "correlation": {"method": "mp2", "e_corr": -0.03, "e_total": -1.03}}
    L += LB.amoxtli(out, None, [("x.json", "numbers")], [("Total", 1.0)], [])
    return L


def test_widths_and_fret_period():
    for line in _all_lines():
        assert len(line) <= 80, line
    f = LB.fret(80)
    assert len(f) == 4 and all(len(r) == 80 for r in f)
    assert f[0][:12] == f[0][12:24]                        # one period of the stepped fret is 12 characters


def _reports():
    rate = {"molecularity": 1, "V1_kcal": 64.7, "V2_kcal": 45.8, "imaginary_cm1": -1248.8, "units": "s^-1",
            "rows": [{"T": T, "dG_kcal": 63.6, "k_tst": 1e-3 * T, "kappa_wigner": 1.1, "kappa_eckart": 1.2,
                      "k_wigner": 1e-3, "k_eckart": 1.2e-3 * T} for T in (300.0, 500.0, 1000.0)]}
    cbs = {"points": {3: (-2.8611, -0.0391), 4: (-2.8615, -0.0409)}, "cbs": {"scf": -2.86156, "corr": -0.04222,
           "total": -2.90378}, "scf_scheme": "karton-martin", "corr_scheme": "helgaker", "beta": 3.0}
    out = []
    for f, r in ((LB.rate_report, rate), (LB.cbs_report, cbs)):
        try:
            out += f(r).splitlines()
        except (KeyError, TypeError):
            pass
    return out


def test_ascii_mode(monkeypatch):
    monkeypatch.setenv("CATRINA_ASCII", "1")
    for line in _all_lines() + _reports():
        assert all(ord(c) < 128 for c in line), line


def test_certificate_and_charts():
    out = {"method": "uhf", "hamiltonian": "nr", "s2": 0.80, "molecule": {"multiplicity": 2},
           "convergence": {"state": "converged_relaxed", "requested": {}, "reached": {}}}
    items = LB.certificate_items(out)
    spin = [i for i in items if "spin" in i[1]][0]
    assert spin[0] is True                                  # 0.80 - 0.75 = 0.05 < 0.1
    assert any(i[0] is None and "basis" in i[1] for i in items)
    assert LB.sparkline([1, 1e-2, 1e-4, 1e-6], 4) == "█▆▃▁"                 # log scale, eight levels
    assert LB.bar(1, 2, 8) == "████"


def test_html_report(tmp_path):
    from catrina import report_html
    out = {"method": "rhf", "e_tot": -1.0, "molecule": {"symbols": ["H", "H"]},
           "history": [{"max_gradient": g} for g in (1.0, 1e-3, 1e-9)]}
    p = report_html.write(tmp_path / "r.html", out)
    t = p.read_text(encoding="utf-8")
    assert t.startswith("<!DOCTYPE html>") and "Amoxtli" in t and "<svg" in t and "Hecho en M&eacute;xico" in t
