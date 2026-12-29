"""Variational TST along the HCN <-> HNC IRC (RHF/STO-3G): projected frequencies continuous through the
saddle point, k_GT(0) = catrina-rate TST, k_CVT <= k_TST."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_cvt_hcn(tmp_path):
    from catrina import kinetics as K, ts as TS, vtst as V
    sym = ["H", "C", "N"]
    guess = np.array([[1.0, 1.1, 0.0], [0.0, 0.0, 0.0], [1.17, 0.0, 0.0]]) / 0.529177210903
    surf = TS.AnalyticSurface(sym, "sto-3g", "rhf")
    m = [1.00782503223, 12.0, 14.00307400443]
    r = TS.find_ts(surf, x_guess=guess.ravel(), masses_u=m, irc_steps=12)
    assert r["is_transition_state"]
    end = np.array(r["irc"]["backward"][-1]["coords_bohr"])           # one of the two minima
    from catrina.geometry import optimize
    opt = optimize(surf, end.ravel(), gtol=1e-5)
    Hr = TS.hessian(surf, opt["coords_bohr"].ravel())
    fr, _ = TS.frequencies(Hr, opt["coords_bohr"].ravel(), m, list(range(9)))
    react = {"e": opt["energy"], "freqs": [f for f in fr if f > 1.0], "masses_u": m,
             "coords_bohr": opt["coords_bohr"].tolist(), "multiplicity": 1, "sigma": 1}
    ts_state = {"e": r["energy"], "freqs": r["frequencies_cm1"], "masses_u": m, "coords_bohr": r["coords_bohr"],
                "multiplicity": 1, "sigma": 1}
    x0 = np.array(r["irc"]["forward"][0]["coords_bohr"]).ravel()
    mode = np.array(r["irc"]["forward"][1]["coords_bohr"]).ravel() - x0
    res = V.cvt(surf, r["irc"], mode, m, [react], [300.0, 1500.0], every=3)
    p0 = [p for p in res["points"] if p["s"] == 0.0][0]
    assert np.allclose(p0["freqs"], [f for f in r["frequencies_cm1"] if f > 0], atol=2.0)
    kt = K.rates([react], ts_state, [300.0, 1500.0], tunnelling=())["rows"]
    for a, b in zip(res["rates"], kt):
        assert a["k_tst"] == pytest.approx(b["k_tst"], rel=2e-3)
        assert a["k_cvt"] <= a["k_tst"] * (1 + 1e-12)
