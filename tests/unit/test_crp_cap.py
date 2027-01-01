"""CAP Green's-function cumulative reaction probability (catrina.crp_cap) against the exact coupled-channel Numerov
solution (catrina.crp) on the curved-valley model, and the RPMD reactant reference for oblique valleys."""
import math

import numpy as np
import pytest

from catrina import crp, crp_cap, vtst as VT

AM = VT.AMU_ME


def test_cap_equals_numerov_near_threshold_and_above():
    Vg, *_ = crp.curved_channel_model(0.6)
    ref = crp.CRP2D(Vg, AM, np.linspace(-9, 9, 901), np.linspace(-2.4, 3.0, 40))
    w = math.sqrt(0.6 / AM)
    emin = 5e-4
    L = crp_cap.transmission_free_length(emin, AM)
    xe = 5.0 + L
    x = np.linspace(-xe, xe, int(2 * xe / 0.05) + 1)
    y = np.linspace(-2.6, 3.4, 91)
    cap = crp_cap.CAP2D(Vg, AM, x, y, lambda X, Y: crp_cap.transmission_free(-X - 5.0, emin, AM),
                        lambda X, Y: crp_cap.transmission_free(X - 5.0, emin, AM))
    for E, tol in ((0.5 * w + 0.002, 2e-2), (0.5 * w + 0.012, 1e-3), (1.5 * w + 0.001, 1e-3)):
        assert cap.N(E) == pytest.approx(ref.probabilities(E)[2], rel=tol)


def test_rpmd_classical_limit_matches_direct_quadrature_on_oblique_valley():
    """One bead: the RPMD static factor is classical TST, whose absolute value is a 1D quadrature over the TS
    line; checks the mean-force integration from a reactant plane that crosses the valley obliquely."""
    from catrina import rpmd as R
    from catrina.rpmd_collinear import CollinearSurface
    De, be, re, k = 0.1745, 1.04435, 1.4011, 0.18

    def QJ(r):
        E1 = De * (np.exp(-2 * be * (r - re)) - 2 * np.exp(-be * (r - re)))
        E3 = De / 2 * (np.exp(-2 * be * (r - re)) + 2 * np.exp(-be * (r - re)))
        return (E1 * (1 + k) + E3 * (1 - k)) / 2 / (1 + k), (E1 * (1 + k) - E3 * (1 - k)) / 2 / (1 + k)

    def V(r1, r2):
        (Q1, J1), (Q2, J2), (Q3, J3) = QJ(r1), QJ(r2), QJ(r1 + r2)
        return Q1 + Q2 + Q3 - np.sqrt(0.5 * ((J1 - J2) ** 2 + (J2 - J3) ** 2 + (J3 - J1) ** 2))
    g = np.concatenate([np.arange(0.9, 3.5, 0.1), np.arange(3.5, 6.01, 0.25), np.arange(6.5, 10.01, 0.5)])
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    s = CollinearSurface(g, V(G1, G2), [1.00782503] * 3, V(re, 50.0))
    q, _, _, U = s.saddle((1.75, 1.75))
    n = U[:, 0]
    if s.to_bonds(*(q + 0.5 * n))[0] > s.to_bonds(*(q - 0.5 * n))[0]:
        n = -n
    e = np.array([-n[1], n[0]])
    T = 1000.0
    beta = 1 / (R.KB_AU * T)
    u = np.linspace(-3, 3, 6001)
    rho = (s.mu / (2 * math.pi * beta)) * np.trapezoid(np.exp(-beta * s.V(q[None] + u[:, None] * e[None])), u)
    K_direct = 2 * math.pi * (2 * math.pi * beta * s.mu) ** -0.5 * rho
    r = R.rpmd_rate_nd(s.V, s.G, q, n, [s.mu, s.mu], T, 1, hess_ts=s.hessian(q), samples=20000, ntraj=50,
                       xi_reactant=-3.0, dynamics=False)
    assert r["K_static"] == pytest.approx(K_direct, rel=0.02)
