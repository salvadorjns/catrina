"""RPMD rate theory in 1D: exact for a parabolic barrier (Bell's kappa) within the sampling error, one bead =
classical, and for a symmetric Eckart barrier below the exact quantum kappa by the amounts known for RPMD."""
import math

import numpy as np
import pytest

from catrina import rpmd as R
from catrina import tunnelling as TN

M, W, V0 = 1836.0, 0.005, 0.02


def test_parabolic_barrier_is_bells():
    Vp = lambda q: V0 - 0.5 * M * W * W * q ** 2
    for T in (500.0, 300.0):
        r = R.kappa_rpmd(Vp, None, 0.0, V0, M, T, 32, Vref=V0, samples=100000, dynamics=False)
        assert r["static"] == pytest.approx(TN.bell_parabolic(W, T), abs=4 * r["static_error"] + 1e-3)


def test_one_bead_is_classical():
    a = math.sqrt(2 * V0 / M) / W
    Ve = lambda q: V0 / np.cosh(q / a) ** 2
    dVe = lambda q: -2 * V0 / a * np.tanh(q / a) / np.cosh(q / a) ** 2
    r = R.kappa_rpmd(Ve, dVe, 0.0, V0, M, 300.0, 1, samples=1000, ntraj=500)
    assert r["static"] == pytest.approx(1.0, abs=1e-12)
    assert 0.98 < r["recrossing"] <= 1.0 + 1e-12


def test_eckart_against_exact():
    a = math.sqrt(2 * V0 / M) / W
    Ve = lambda q: V0 / np.cosh(q / a) ** 2
    dVe = lambda q: -2 * V0 / a * np.tanh(q / a) / np.cosh(q / a) ** 2
    s, V = TN.eckart_profile(V0, W, M)
    for T, lo in ((500.0, 0.93), (300.0, 0.88), (200.0, 0.72)):
        r = R.kappa_rpmd(Ve, dVe, 0.0, V0, M, T, 64, samples=200000, ntraj=800)
        ratio = r["kappa"] / TN.kappa_exact(s, V, M, T)
        assert lo < ratio < 1.02                     # RPMD underestimates deep tunnelling through Eckart barriers


def _model(cpl, wy=0.01):
    a = math.sqrt(2 * V0 / M) / W

    def V(x):
        return V0 / np.cosh(x[0] / a) ** 2 + 0.5 * M * wy ** 2 * (x[1] - cpl * x[0] ** 2) ** 2

    def G(x):
        t, se, y = np.tanh(x[0] / a), 1 / np.cosh(x[0] / a) ** 2, x[1] - cpl * x[0] ** 2
        return np.array([-2 * V0 / a * t * se + M * wy ** 2 * y * (-2 * cpl * x[0]), M * wy ** 2 * y])

    def H(x, h=1e-5):
        return np.array([(G(x + h * e) - G(x - h * e)) / (2 * h) for e in np.eye(2)])
    return V, G, H


def test_multidimensional_instanton_separable_limit():
    """2D instanton (Eckart x harmonic, uncoupled): kappa independent of N (32-128 beads within 1.2 %), equal to
    the energy-domain 1D instanton (1 %) and within 2 % of the exact quantum kappa at 200 K."""
    V, G, H = _model(0.0)
    s, Vs = TN.eckart_profile(V0, W, M)
    T = 200.0
    beta = 1 / (R.KB_AU * T)
    ks = []
    for N in (32, 64, 128):
        inst = R.instanton(V, G, H, [0, 0], [1, 0], [M, M], T, N)
        logQr = 0.5 * math.log(M / (2 * math.pi * beta)) + R.log_rp_partition_harmonic(np.array([[M * 1e-4]]),
                                                                                         [M], T, N)
        k = math.exp(R.instanton_rate(inst, [M, M], T, logQr))
        ks.append(k / (math.exp(-beta * V0) / (2 * math.pi * beta) / math.sqrt(M / (2 * math.pi * beta))))
    assert max(ks) / min(ks) < 1.012
    assert ks[-1] == pytest.approx(TN.kappa_instanton_1d(s, Vs, M, T)[0], rel=0.01)
    assert ks[-1] == pytest.approx(TN.kappa_exact(s, Vs, M, T), rel=0.02)


def _asym_eckart():
    A, B, a = -18 / math.pi, 13.5 / math.pi, 8 / math.sqrt(3 * math.pi)
    V = lambda q: A / (1 + np.exp(-2 * q / a)) + B / np.cosh(q / a) ** 2              # noqa: E731

    def dV(q):
        e = np.exp(-2 * q / a)
        return A * (2 / a) * e / (1 + e) ** 2 - 2 * B / a * np.tanh(q / a) / np.cosh(q / a) ** 2
    qt = -(a / 2) * math.log(2)
    return V, dV, qt, float(V(np.array([qt]))[0])


def test_low_temperature_rpmd_asymmetric_eckart_beta4():
    """Craig & Manolopoulos (2005) Table I, beta = 4 (natural units): RPMD kappa = 2.0."""
    V, dV, qt, Vt = _asym_eckart()
    r = R.kappa_rpmd_lowT(V, dV, "auto", Vt, 1.0, 1 / (R.KB_AU * 4.0), 64, x_far=-12.0, x_end=0.5, sweeps=2000,
                          ntraj=1000, t_end=40.0, replicas=2, npts=41)
    assert 1.85 < r["kappa"] < 2.1 and r["recrossing"] > 0.95


@pytest.mark.slow
def test_low_temperature_rpmd_asymmetric_eckart_beta8_deep_tunnelling():
    """beta = 8, below the crossover: RPMD kappa = 28 (exact quantum 26); importance weights are not used."""
    V, dV, qt, Vt = _asym_eckart()
    r = R.kappa_rpmd_lowT(V, dV, "auto", Vt, 1.0, 1 / (R.KB_AU * 8.0), 256, x_far=-12.0, x_end=0.5, sweeps=3000,
                          ntraj=2000, t_end=60.0, replicas=3)
    assert 24.0 < r["kappa"] < 32.0


@pytest.mark.slow
def test_low_temperature_rpmd_2d_separable_equals_1d_times_transverse():
    """rpmd_rate_nd_lowT on the uncoupled valley (c = 0) at 300 K equals the 1D low-temperature RPMD times the
    transverse ring-polymer partition function (exact separable RPMD), here with 16 beads."""
    from catrina import crp
    AM = 1822.888486
    _, Vq, Gq, Hq = crp.curved_channel_model(0.0)
    T, n = 300.0, 16
    r = R.rpmd_rate_nd_lowT(Vq, Gq, [0, 0], [1, 0], [AM, AM], T, n, xi_reactant=-3.0, xi_end=0.6, hess_ts=Hq([0, 0]),
                            npts=31, chains=48, sweeps=600, burn=200, ntraj=600, replicas=2)
    V1 = lambda q: 0.02 / np.cosh(q / 0.6) ** 2                                  # noqa: E731
    dV1 = lambda q: -2 * 0.02 / np.cosh(q / 0.6) ** 2 * np.tanh(q / 0.6) / 0.6    # noqa: E731
    k1 = R.kappa_rpmd_lowT(V1, dV1, "auto", 0.02, AM, T, n, x_far=-4.5, x_end=1.0, sweeps=8000, ntraj=1500,
                           t_end=4000.0, replicas=3, npts=41)
    beta = 1 / (R.KB_AU * T)
    K1 = math.exp(-beta * 0.02) * k1["kappa"] / beta
    qy = math.exp(R.log_rp_partition_harmonic(np.array([[0.6]]), [AM], T, n))
    assert r["K"] / (K1 * qy) == pytest.approx(1.0, abs=0.06)
