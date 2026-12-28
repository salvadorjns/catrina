"""Transition states: P-RFO, NEB-CI, IRC and the frequency check (catrina.ts)."""
import numpy as np
import pytest

from catrina import ts


class MullerBrown:
    """The Muller-Brown surface on the x, y coordinates of the first atom of two (the other ones frozen)."""
    A = [-200, -100, -170, 15]; a = [-1, -1, -6.5, 0.7]; b = [0, 0, 11, 0.6]; c = [-10, -10, -6.5, 0.7]
    X0 = [1, 0, -0.5, -1]; Y0 = [0, 0.5, 1.5, 1]

    def __init__(self):
        self.frozen = [2, 3, 4, 5]
        self.active = [0, 1]
        self.calls = 0

    def _terms(self, x):
        X, Y = x[0], x[1]
        for A, a, b, c, x0, y0 in zip(self.A, self.a, self.b, self.c, self.X0, self.Y0):
            yield A * np.exp(a * (X - x0) ** 2 + b * (X - x0) * (Y - y0) + c * (Y - y0) ** 2) / 100, a, b, c, X - x0, Y - y0

    def energy(self, x):
        self.calls += 1
        return float(sum(t[0] for t in self._terms(x)))

    def gradient(self, x):
        g = np.zeros(6)
        for e, a, b, c, dx, dy in self._terms(x):
            g[0] += e * (2 * a * dx + b * dy)
            g[1] += e * (b * dx + 2 * c * dy)
        return g


SADDLE1 = np.array([-0.82200, 0.62431])
MIN_A, MIN_B = np.array([-0.558, 1.442, 0, 0, 0, 0.]), np.array([-0.050, 0.467, 0, 0, 0, 0.])


def test_prfo_finds_the_muller_brown_saddle():
    s = MullerBrown()
    r = ts.prfo(s, np.array([-0.6, 0.5, 0, 0, 0, 0.]))
    assert r["converged"]
    assert np.allclose(r["coords_bohr"].reshape(-1)[:2], SADDLE1, atol=1e-4)
    assert r["history"][-1]["negative_eigenvalues"] == 1


def test_neb_ci_then_prfo_and_irc():
    s = MullerBrown()
    r = ts.find_ts(s, x_react=MIN_A, x_prod=MIN_B, masses_u=np.ones(2), images=8, irc_steps=400)
    assert r["is_transition_state"] and r["n_imaginary"] == 1
    assert np.allclose(np.array(r["coords_bohr"]).reshape(-1)[:2], SADDLE1, atol=1e-4)
    ends = [np.array(r["irc"][k][-1]["coords_bohr"]).reshape(-1)[:2] for k in ("forward", "backward")]
    d = sorted(min(np.linalg.norm(e - m[:2]) for m in (MIN_A, MIN_B)) for e in ends)
    assert d[-1] < 0.15                                   # both branches go down to the two minima


def test_bofill_keeps_negative_curvature():
    rng = np.random.default_rng(1)
    Htrue = np.diag([-0.4, 0.3, 0.8])
    H = np.diag([-0.3, 0.5, 0.6])
    for _ in range(20):
        dx = rng.normal(size=3) * 0.05
        H = ts.bofill(H, dx, Htrue @ dx)
    assert np.linalg.eigvalsh(H)[0] < 0
    assert np.allclose(H, Htrue, atol=0.05)


def test_kabsch_alignment():
    A = np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.2, 0], [0, 0, 0.7]])
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    B = A @ R.T + [3, -1, 2]
    assert np.allclose(ts.kabsch_align(A, B), A, atol=1e-10)


def test_hcn_hnc_transition_state():
    pytest.importorskip("pyscf")
    X = np.array([[1.10, 0.0, 0.60], [0.0, 0.0, 0.0], [0.0, 0.0, 1.17]]) / ts.BOHR_A
    s = ts.AnalyticSurface(["H", "C", "N"], "sto-3g", "rhf")
    r = ts.find_ts(s, x_guess=X, masses_u=np.array([1.008, 12.0, 14.003]), irc_steps=25)
    assert r["is_transition_state"]
    assert abs(r["imaginary_frequency_cm1"] + 1248.8) < 5.0
    assert abs(r["energy"] + 91.5648510) < 1e-5
    ends = [np.array(r["irc"][k][-1]["coords_bohr"]) * ts.BOHR_A for k in ("forward", "backward")]
    hc = sorted(np.linalg.norm(e[0] - e[1]) for e in ends)
    assert hc[0] < 1.2 and hc[1] > 1.6                   # one branch is HCN, the other HNC
