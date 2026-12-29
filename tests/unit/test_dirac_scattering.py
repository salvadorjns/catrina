"""One-dimensional Dirac scattering (catrina.dirac_scattering) against exact results:
current conservation T + R = 1; the Schroedinger rectangular barrier in the nonrelativistic limit (relative
difference of order E_kin/mc^2); Klein's analytic step transmission, including the supercritical step
V0 > E + mc^2 where the transmitted wave lives on the negative-energy branch (Klein paradox) and the gap region
where it is evanescent."""
import numpy as np
import pytest

from catrina import dirac_scattering as D

C = D.C_AU
MC2 = C * C


@pytest.mark.parametrize("ek,V0,a", [(0.5, 1.0, 1.0), (0.8, 1.0, 2.0), (1.5, 1.0, 1.0), (0.2, 0.5, 3.0)])
def test_nonrelativistic_limit(ek, V0, a):
    T, R = D.rectangular_barrier(MC2 + ek, V0, a)
    assert abs(T + R - 1) < 1e-12
    assert T == pytest.approx(D.schroedinger_rectangular(ek, V0, a), rel=5e-5)


@pytest.mark.parametrize("ek,V0", [(0.5, 3.0), (1.0, 2.5), (0.3, 0.2), (2.0, 4.5)])
def test_klein_step(ek, V0):
    E = MC2 * (1 + ek)
    T, R = D.transfer_matrix(E, [0.0], [], V_right=V0 * MC2)
    assert abs(T + R - 1) < 1e-12
    assert T == pytest.approx(D.klein_step(E, V0 * MC2), abs=1e-12)


def test_klein_tunnelling_through_a_supercritical_barrier():
    """A barrier higher than E + mc^2 transmits (Klein tunnelling) and shows transmission resonances: T = 1 when
    the barrier holds an integer number of half wavelengths of the negative-energy wave."""
    c, m = 10.0, 1.0
    E, V0 = np.sqrt(80.0 ** 2 + 100.0 ** 2), 250.0
    k = np.sqrt((E - V0) ** 2 - 100.0 ** 2) / c
    Ts = [D.rectangular_barrier(E, V0, a, m, c)[0] for a in (np.pi / k, 2 * np.pi / k, 0.6)]
    assert Ts[0] == pytest.approx(1.0, abs=1e-10) and Ts[1] == pytest.approx(1.0, abs=1e-10) and 0 < Ts[2] < 1


def _smooth(x, V0, a, s):
    return V0 / 2 * (np.tanh((x + a / 2) / s) - np.tanh((x - a / 2) / s))


def _compare_td(V0, a, s, n, L, x0, slow=False):
    c, m, p0, sk = 10.0, 1.0, 8.0, 0.08
    E0 = np.sqrt((c * p0) ** 2 + (m * c * c) ** 2)
    xe = np.linspace(-a / 2 - 12 * s, a / 2 + 12 * s, 3001)
    vs = _smooth(0.5 * (xe[1:] + xe[:-1]), V0, a, s)
    ks = np.linspace(p0 - 5 * sk, p0 + 5 * sk, 121)
    w = np.exp(-(ks - p0) ** 2 / (2 * sk ** 2))
    w /= w.sum()
    Ts = sum(wi * D.transfer_matrix(np.sqrt((c * k) ** 2 + (m * c * c) ** 2), xe, vs, m, c)[0] for k, wi in zip(ks, w))
    x = np.linspace(-L, L, n, endpoint=False)
    V = _smooth(x, V0, a, s)
    V[np.abs(V) < 1e-9 * V0] = 0
    Tt, norm = D.time_dependent_transmission(V, x, E0, sk, x0, m=m, c=c)
    return Tt, Ts, norm


def test_wave_packet_tunnelling_equals_stationary():
    """Below E + mc^2 (ordinary relativistic tunnelling): the transmitted probability of a time-dependent packet
    equals the momentum average of the stationary T (c = 10 au makes the relativistic regime cheap)."""
    Tt, Ts, norm = _compare_td(60.0, 0.15, 0.03, 4096, 100.0, -40.0)
    assert abs(norm - 1) < 1e-9 and 0.05 < Ts < 0.95
    assert Tt == pytest.approx(Ts, rel=0.02)


@pytest.mark.slow
def test_wave_packet_klein_tunnelling_equals_stationary():
    """Supercritical smooth barrier (V0 = 250 > E + mc^2 = 228): TD 0.00173 = stationary 0.00173."""
    Tt, Ts, norm = _compare_td(250.0, 0.8, 0.08, 8192, 160.0, -60.0)
    assert Tt == pytest.approx(Ts, rel=0.03)
