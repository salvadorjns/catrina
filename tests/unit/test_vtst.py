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


@pytest.mark.slow
def test_reaction_path_curvature_on_a_fine_irc():
    """HCN <-> HNC, RHF/STO-3G: on a fourth-order IRC (first step 0.001, step 0.025 amu^1/2 bohr) the Page-McIver
    curvature from the Hessian equals the curvature of the computed path (second differences) within 3 % away
    from the saddle and 10 % at |s| = 0.1; on the default RK2 IRC (step 0.1) it does not (that path is off the MEP
    near the saddle), which is why catrina-vtst --tunnelling recomputes the path."""
    from catrina import ts as TS, vtst as V
    sym = ["H", "C", "N"]
    guess = np.array([[1.0, 1.1, 0.0], [0.0, 0.0, 0.0], [1.17, 0.0, 0.0]]) / 0.529177210903
    surf = TS.AnalyticSurface(sym, "sto-3g", "rhf")
    m = [1.00782503223, 12.0, 14.00307400443]
    r = TS.find_ts(surf, x_guess=guess.ravel(), masses_u=m, irc_steps=2)
    x0 = np.array(r["coords_bohr"]).ravel()
    mode = np.array(r["irc"]["forward"][1]["coords_bohr"]).ravel() - x0
    irc = TS.irc(surf, x0, mode, m, step=0.025, first_step=0.001, order=4, s_max=0.6, max_steps=200)
    pts = V.path_points(irc)
    sm = np.sqrt(np.repeat(np.asarray(m, float), 3))
    Q = [np.asarray(p["coords_bohr"]).ravel() * sm for p in pts]
    S = np.array([p["s"] for p in pts])
    for target, tol in ((-0.5, 0.03), (-0.1, 0.10), (0.1, 0.10), (0.5, 0.03)):
        k = int(np.argmin(np.abs(S - target)))
        x = Q[k] / sm
        _, _, kh = V.path_curvature_data(TS.hessian(surf, x), surf.gradient(x), x, m)
        d2 = ((Q[k + 1] - Q[k]) / (S[k + 1] - S[k]) - (Q[k] - Q[k - 1]) / (S[k] - S[k - 1])) / (0.5 * (S[k + 1] - S[k - 1]))
        assert kh == pytest.approx(np.linalg.norm(d2), rel=tol)


def test_sct_on_a_curved_two_dimensional_path():
    """Zero curvature: SCT = ZCT exactly; curvature lowers ZCT (longer path) and SCT cuts the corner (> ZCT) with
    0 < mu_eff/mu < 1; the Hessian curvature formula equals the geometric curvature of the path (1e-4)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import _sct_model as M
    from catrina import vtst as V
    r0 = V.tunnelling_kappa(M.points(0.0), [200.0, 300.0])
    assert r0["kappa_SCT"] == pytest.approx(r0["kappa_ZCT"], rel=1e-12)
    r = V.tunnelling_kappa(M.points(0.3), [200.0, 300.0])
    for T in (200.0, 300.0):
        assert r["kappa_SCT"][T] > r["kappa_ZCT"][T] and r["kappa_ZCT"][T] < r0["kappa_ZCT"][T]
    assert 0.5 < min(r["mu_eff_over_mu"]) < 1.0
    Vf, G, H = M.model(0.3)
    P, s = M.mep(G, 0.0005)
    i = int(np.argmin(np.abs(s - 0.6)))
    g = G(P[i])
    t = g / np.linalg.norm(g)
    L = np.array([-t[1], t[0]])
    d2 = (P[i + 1] - 2 * P[i] + P[i - 1]) / ((s[i + 1] - s[i]) * (s[i] - s[i - 1]))
    assert abs(L @ H(P[i]) @ g) / (g @ g) == pytest.approx(np.linalg.norm(d2), rel=1e-4)


def test_sct_mass_is_pilgrims_equation():
    """Liu et al. 1993 eq. 14 as Pilgrim writes it, tbar = [sum (B_mF/t_m^2)^2]^(-1/4) sqrt(kappa) and
    f = min(1, exp(-2 kappa tbar - (kappa tbar)^2 + (dtbar/ds)^2)), equals catrina's mu_eff on the curved model."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import _sct_model as M
    from catrina import vtst as V
    pts = sorted(M.points(0.3), key=lambda p: p["s"])
    r = V.tunnelling_kappa(pts, [300.0])
    mu = V.AMU_ME
    s, tb, kap, good = [], [], [], []
    for p in pts:
        s.append(p["s"])
        if p["kappa_m"] is None or p["gradient_norm"] < 0.02 * max(q["gradient_norm"] for q in pts):
            tb.append(np.nan); kap.append(np.nan); continue
        b = np.asarray(p["kappa_m"]); tp = np.sqrt(1.0 / (mu * np.asarray(p["omega_au"])))
        k = np.sqrt(np.sum(b ** 2))
        tb.append(np.sum((b / tp / tp) ** 2) ** -0.25 * np.sqrt(k)); kap.append(k)
    s, tb, kap = map(np.asarray, (s, tb, kap))
    g = np.isfinite(tb)
    tb, kap = np.interp(s, s[g], tb[g]), np.interp(s, s[g], kap[g])
    f = np.minimum(1.0, np.exp(-2 * kap * tb - (kap * tb) ** 2 + np.gradient(tb, s) ** 2))
    assert np.allclose(f, r["mu_eff_over_mu"], rtol=1e-12, atol=1e-14)
