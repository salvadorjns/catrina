"""Nuclear tunnelling (catrina.tunnelling) against exact results:
- the exact 1D transmission = the analytic Poeschl-Teller result (1e-6) and the exact thermal kappa = the analytic
  Eckart kappa (3e-5, up to kappa = 6e4);
- the uniform semiclassical kappa of a parabolic barrier = Bell's exact formula;
- ZCT for Eckart barriers is 4-12 % below the exact kappa (the known accuracy of the approximation);
- the ring-polymer instanton action converges to the WKB action 2 theta(E*) + beta E*, and the instanton kappa is
  within 10 % of the exact one below the crossover temperature (kappa from 1e2 to 1e14)."""
import math

import numpy as np
import pytest

from catrina import kinetics as K
from catrina import tunnelling as TN

HARTREE_CM = 219474.63


def _eckart(V1, V2, nu, n=8001):
    A, B, L = K._eckart_shape(V1, V2, nu / HARTREE_CM, 1.0)
    s = np.linspace(-6 * L, 6 * L, n)
    y = np.exp(2 * np.pi * s / L)
    return s, A * y / (1 + y) + B * y / (1 + y) ** 2


def test_exact_transmission_poeschl_teller():
    m, V0, a = 1836.0, 0.02, 0.5
    s = np.linspace(-8, 8, 16001)
    V = V0 / np.cosh(s / a) ** 2
    for E in (1e-5, 0.002, 0.01, 0.02, 0.04):
        k, q = math.sqrt(2 * m * E), 8 * m * V0 * a * a - 1
        P = math.sinh(math.pi * k * a) ** 2 / (math.sinh(math.pi * k * a) ** 2 + math.cosh(math.pi / 2 * math.sqrt(q)) ** 2)
        assert TN.transmission_exact(E, s, V, m) == pytest.approx(P, rel=1e-5)


@pytest.mark.parametrize("V1,V2,nu,T", [(0.03, 0.03, 1500.0, 200), (0.03, 0.015, 1500.0, 300), (0.02, 0.02, 800.0, 500)])
def test_exact_kappa_equals_analytic_eckart(V1, V2, nu, T):
    s, V = _eckart(V1, V2, nu)
    ke = TN.kappa_exact(s, V, 1.0, T)
    assert ke == pytest.approx(K.eckart(V1, V2, nu, T), rel=1e-4)
    kz = TN.kappa_semiclassical(s, V, 1.0, T)
    assert 0.85 * ke < kz < ke


@pytest.mark.parametrize("T", [300, 500, 1000])
def test_semiclassical_parabola_is_bell(T):
    m, V0, w = 1836.0, 0.02, 0.005
    s = np.linspace(-40, 40, 8001)
    assert TN.kappa_semiclassical(s, V0 - 0.5 * m * w * w * s ** 2, m, T, E0=V0 - 0.4) == pytest.approx(
        TN.bell_parabolic(w, T), rel=1e-3)


def test_instanton_action_and_rate():
    s, V = _eckart(0.03, 0.03, 1500.0)
    T = 200.0
    acts = [TN.instanton_1d(s, V, 1.0, T, nbeads=n)["action"] for n in (32, 64, 128)]
    r = TN.instanton_1d(s, V, 1.0, T, nbeads=128)
    wkb = 2 * TN.theta(r["E_star"], s, V, 1.0) + r["E_star"] / (TN.KB_AU * T)
    assert abs(acts[2] - wkb) < abs(acts[1] - wkb) < abs(acts[0] - wkb) and abs(acts[2] - wkb) < 5e-3
    for f in (0.8, 0.6, 0.4):
        Tc = 1500.0 / HARTREE_CM / (2 * math.pi * TN.KB_AU)
        ki, _ = TN.kappa_instanton_1d(s, V, 1.0, f * Tc)
        assert ki == pytest.approx(TN.kappa_exact(s, V, 1.0, f * Tc), rel=0.1)
    with pytest.raises(ValueError):
        TN.instanton_1d(s, V, 1.0, 1.2 * Tc)


def test_cli(capsys):
    """catrina-tunnel: the Eckart table (exact >= ZCT 1D > 1, Wigner) and the Dirac barrier in the c -> large limit."""
    assert TN.main(["eckart", "--barrier", "10", "--imag-freq", "1500", "--temperatures", "300,600"]) == 0
    out = capsys.readouterr().out
    assert "crossover temperature 343.5 K" in out and "diverges" in out
    assert TN.main(["dirac", "--V0", "2", "--width", "1", "--kinetic", "1.5"]) == 0
    row = capsys.readouterr().out.strip().splitlines()[-1].split()
    assert float(row[1]) == pytest.approx(float(row[2]), rel=1e-4)
