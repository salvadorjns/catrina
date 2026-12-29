"""Growing-string method on the Mueller-Brown surface: the climbing node converges to the known saddle point
(-0.822, 0.624), E = -40.665, and the path passes the intermediate minimum and the second saddle."""
import numpy as np
import pytest
from scipy.optimize import minimize


def test_gsm_mueller_brown():
    from catrina import gsm as G
    mb = G.MullerBrown()
    A = minimize(mb.energy, [-0.55, 1.44], jac=mb.gradient).x
    B = minimize(mb.energy, [0.62, 0.03], jac=mb.gradient).x
    X = G.grow(mb, A, B, nodes=15, perp_steps=6, step=2e-3)
    r = G.optimize_string(mb, X, max_iter=3000, step=3e-4, ftol=1e-2)
    ts = r["ts_guess"]
    assert r["converged"]
    assert np.allclose(ts, [-0.82200, 0.62431], atol=2e-4) and mb.energy(ts) == pytest.approx(-40.6648, abs=1e-3)
    assert np.max(np.abs(mb.gradient(ts))) < 0.05
    E = r["energies"]
    assert min(E[6:-2]) < -79.0                       # the intermediate minimum (-80.77) lies on the path
