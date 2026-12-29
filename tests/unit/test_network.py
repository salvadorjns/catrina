"""Reaction networks (catrina.network): exact first-order kinetics, rate equations, KMC and equilibrium."""
import math

import numpy as np
import pytest

from catrina import kinetics, network as N


def _net(reactions, x0, times):
    sp = list(x0)
    return {"species": sp, "x0": np.array([x0[s] for s in sp], float), "times": np.array(times, float),
            "reactions": [{"from": f, "to": t, "k": k} for f, t, k in reactions], "temperature": 298.15}


def test_reversible_and_consecutive_first_order_against_analytic():
    kf, kb = 2e-3, 5e-4
    net = _net([(["A"], ["B"], kf), (["B"], ["A"], kb)], {"A": 1.0, "B": 0.0}, [0, 100, 500, 2000, 1e4])
    t, x, how = N.solve(net)
    xa = (kb + kf * np.exp(-(kf + kb) * t)) / (kf + kb)
    assert "matrix exponential" in how and np.abs(x[:, 0] - xa).max() < 1e-12
    assert N.time_scales(net)[0] == pytest.approx(1 / (kf + kb))
    assert x[-1, 1] / x[-1, 0] == pytest.approx(kf / kb, rel=1e-6)          # detailed balance: K = kf/kb
    k1, k2 = 1e-2, 3e-3                                                       # A -> B -> C (Bateman)
    net = _net([(["A"], ["B"], k1), (["B"], ["C"], k2)], {"A": 1.0, "B": 0.0, "C": 0.0}, [0, 50, 200, 1000])
    t, x, _ = N.solve(net)
    b = k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    assert np.abs(x[:, 1] - b).max() < 1e-12 and np.allclose(x.sum(1), 1.0)


def test_second_order_rate_equation():
    k = 0.5
    net = _net([(["A", "A"], ["B"], k)], {"A": 2.0, "B": 0.0}, [0, 0.1, 1, 10])
    t, x, how = N.solve(net)
    assert "LSODA" in how
    assert np.abs(x[:, 0] - 2.0 / (1 + 2 * k * 2.0 * t)).max() < 1e-7


def test_kinetic_monte_carlo_converges_to_the_master_equation():
    net = _net([(["A"], ["B"], 1.0), (["B"], ["A"], 0.4), (["B"], ["C"], 0.3)], {"A": 1.0, "B": 0.0, "C": 0.0},
               [0, 0.5, 1, 2, 5])
    t, x, _ = N.solve(net)
    _, mean, se = N.gillespie(net, molecules=400, runs=300, seed=3)
    assert np.all(np.abs(mean - x) <= 4 * se + 2e-3)


def test_equilibrium_constant_equals_the_ratio_of_tst_rates():
    """With one transition state, kf/kb from Eyring is exp(-dG/RT) exactly; K_c for dn = 1 includes c RT/p."""
    T, G_R, G_P, G_TS = 300.0, -100.0, -100.004, -99.96                      # Eh
    kf = kinetics.eyring(G_TS - G_R, T)
    kb = kinetics.eyring(G_TS - G_P, T)
    K = N.equilibrium_constant((G_P - G_R) * N.EH_J_MOL, T)
    assert kf / kb == pytest.approx(K["K_p"], rel=1e-9)
    K1 = N.equilibrium_constant(-5000.0, T, dn=1)
    assert K1["K_c"] == pytest.approx(K1["K_p"] * N.P0 / (1000 * N.R * T), rel=1e-12)
