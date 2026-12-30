"""Exact 2D cumulative reaction probability (Numerov + DVR coupled channels with exact discrete boundary
conditions) and what it shows about CATRINA's approximate tunnelling methods on a curved valley."""
import math

import numpy as np
import pytest

from catrina import crp, rpmd as R, tunnelling as TN, vtst as VT

AM = VT.AMU_ME


def test_separable_limit_and_unitarity():
    Vg, *_ = crp.curved_channel_model(0.0)
    X = crp.CRP2D(Vg, AM, np.linspace(-8, 8, 1601), np.linspace(-2.2, 2.2, 40))
    w = math.sqrt(0.6 / AM)
    assert X.thresholds[0][:2] == pytest.approx([0.5 * w, 1.5 * w], rel=1e-6)
    xs = np.linspace(-10, 10, 8001)
    V1 = 0.02 / np.cosh(xs / 0.6) ** 2
    for E in (0.5 * w + 0.008, 0.5 * w + 0.016, 1.5 * w + 0.01):
        T, Rf, N = X.probabilities(E)
        ex = sum(TN.transmission_exact_many(np.array([E - (n + 0.5) * w]), xs, V1, AM)[0]
                 for n in range(5) if E > (n + 0.5) * w)
        assert N == pytest.approx(ex, rel=2e-5, abs=1e-10)
        assert np.allclose(T.sum(0) + Rf.sum(0), 1.0, atol=1e-12)


def test_curved_valley_bounds_and_instanton():
    """c = 0.6, 200 K (deep tunnelling): the exact rate lies between CVT/ZCT (below) and CVT/SCT (above, by a
    factor ~3.7: small-curvature overshoot on this model); the ring-polymer instanton is within 15 %."""
    Vg, Vq, Gq, Hq = crp.curved_channel_model(0.6)
    X = crp.CRP2D(Vg, AM, np.linspace(-9, 9, 901), np.linspace(-2.4, 3.0, 40))
    T = 200.0
    K = X.thermal_numerator([T], emax=0.09, ne=200)[0][T]
    pts = crp.mep_points(Vq, Gq, Hq, AM)
    tk = VT.tunnelling_kappa(pts, [T])
    b = 1 / (R.KB_AU * T)
    Kcvt = min(math.exp(-b * (p["V"] + p["omega_au"][0] / 2)) / b / (1 - math.exp(-b * p["omega_au"][0])) for p in pts)
    assert tk["kappa_ZCT"][T] * Kcvt < K < tk["kappa_SCT"][T] * Kcvt
    inst = R.instanton(lambda q: float(Vq(q)), Gq, Hq, [0, 0], [1, 0], [AM, AM], T, 48)
    K_inst = 2 * math.pi * math.exp(R.instanton_rate(inst, [AM, AM], T, 0.0))
    assert K_inst / K == pytest.approx(1.0, abs=0.15)


def test_rpmd_nd_separable_equals_1d_times_transverse():
    """2D RPMD (mean-force integration from the reactant valley, MCMC on the planes) for a separable
    potential = 1D RPMD (exact Gaussian sampling) times the transverse ring-polymer partition function."""
    _, Vq, Gq, Hq = crp.curved_channel_model(0.0)
    T, n = 300.0, 16
    beta = 1 / (R.KB_AU * T)
    r = R.rpmd_rate_nd(Vq, Gq, [0, 0], [1, 0], [AM, AM], T, n, hess_ts=Hq([0, 0]), samples=80000, ntraj=600,
                       seed=3)
    V1 = lambda q: 0.02 / np.cosh(q / 0.6) ** 2
    dV1 = lambda q: -2 * 0.02 / np.cosh(q / 0.6) ** 2 * np.tanh(q / 0.6) / 0.6
    k1 = R.kappa_rpmd(V1, dV1, 0.0, 0.02, AM, T, n, samples=200000, ntraj=600)
    K1 = math.exp(-beta * 0.02) * k1["kappa"] / beta
    qy = math.exp(R.log_rp_partition_harmonic(np.array([[0.6]]), [AM], T, n))
    assert r["K"] / (K1 * qy) == pytest.approx(1.0, abs=0.05)
