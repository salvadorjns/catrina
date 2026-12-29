"""Thermochemistry against NIST-JANAF and rate theory (catrina.kinetics) against exact and independent routes."""
import math

import numpy as np
import pytest

from catrina import kinetics as K
from catrina import thermo

EH_J_MOL = 2625.499639e3


def test_water_entropy_against_janaf():
    # experimental geometry (r = 0.9572 A, 104.52 deg) and fundamentals of H2O; JANAF table H-064 gives
    # S(298.15 K, 0.1 MPa) = 188.834 J/(mol K); RRHO without anharmonicity is expected 0.1-0.3 below
    r, th = 0.9572 / 0.529177210903, math.radians(104.52)
    X = [[0, 0, 0], [r * math.sin(th / 2), 0, r * math.cos(th / 2)], [-r * math.sin(th / 2), 0, r * math.cos(th / 2)]]
    t = thermo.thermochemistry([1594.59, 3656.65, 3755.79], [15.9949146, 1.00782503, 1.00782503], X, 0.0, 1,
                               "C2v", 298.15, 1.0 / 1.01325)
    S = t["s_total"] * EH_J_MOL
    assert abs(S - 188.834) < 0.3
    assert t["symmetry_number"] == 2


@pytest.mark.parametrize("A,B,L", [(0.0, 0.04, 1.2), (-0.01, 0.05, 1.0), (0.008, 0.03, 0.9)])
def test_eckart_transmission_against_schroedinger(A, B, L):
    """The closed formula against the Schroedinger equation integrated across the same barrier."""
    m = 1836.15
    V1, V2, w = K.eckart_parameters(A, B, L, m)
    nu = w * K.HARTREE_J / (K.H * K.C_CM)
    for frac in (0.3, 0.7, 1.0, 1.2):
        E = max(V1 * frac, A + 1e-4) if A > 0 else V1 * frac
        pa = float(K.eckart_transmission(E * K.HARTREE_J, V1 * K.HARTREE_J, V2 * K.HARTREE_J, nu))
        pn = K.transmission_numerical(E, A, B, L, m, n=12000)
        assert abs(pa - pn) < 1e-6 * max(pn, 1e-3)


def test_eckart_wigner_limit_with_the_hbar2_nonlinearity():
    """For hbar omega -> 0 the Eckart factor is 1 + (u^2/24)(1 + 1/(beta V)) for a symmetric barrier: Wigner's
    term times the first nonlinearity correction."""
    T = 300.0
    for kcal in (40.0, 10.0):
        V1 = kcal / 627.509474
        ke, kw = K.eckart(V1, V1, -20.0, T, points=40000), K.wigner(-20.0, T)
        bv = V1 * K.HARTREE_J / (K.KB * T)
        assert abs((ke - 1) / (kw - 1) - (1 + 1 / bv)) < 2e-3


def test_eyring_constants():
    assert K.eyring(0.0, 298.15) == pytest.approx(K.KB * 298.15 / K.H, rel=1e-14)
    assert abs(K.eyring(0.0, 298.15) / 6.2124e12 - 1) < 1e-4
    k = K.eyring(20.0 / 627.509474, 298.15)
    assert k == pytest.approx(K.KB * 298.15 / K.H * math.exp(-20.0 / (1.987204259e-3 * 298.15)), rel=1e-7)
    assert K.wigner(-1000.0, 300.0) == pytest.approx(1 + (K.H * K.C_CM * 1000 / (K.KB * 300)) ** 2 / 24)
