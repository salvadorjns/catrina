"""The H-H-C bend of H + CH4 as a two-dimensional hindered rotor (catrina.rpmd_reduced): harmonic pair for a
stiff bend, free rotor at zero potential, the quadrature solver equal to the tridiagonal one for k(1 - cos)."""
import numpy as np
import pytest

from catrina import rpmd_reduced as RR


def test_rotor_limits():
    w, G = 2.5e-3, 1.0e-4                        # 550 cm-1, a H-atom bend
    assert RR.rotor_zpe(w, G) == pytest.approx(w, rel=0.02)
    assert abs(RR.rotor_zpe(1e-9, G)) < 1e-12
    assert RR.rotor_zpe(-1e-4, G) < 0


def test_quadrature_rotor_equals_tridiagonal():
    w, G = 1.0e-3, 2.0e-4
    k = w * w / G
    e1 = RR.rotor_zpe(w, G)
    e2 = RR.rotor_level(lambda x: k * (1 - x), G)
    assert e1 == pytest.approx(e2, abs=1e-10)


def test_harmonic_well_gives_hbar_omega():
    w, G = 2.0e-3, 1.0e-4
    k = w * w / G
    e = RR.rotor_level(lambda x: 0.5 * k * np.arccos(np.clip(x, -1, 1)) ** 2, G)
    # 2D isotropic oscillator (m = 0): hbar omega, less the curvature of the sphere (about G/6 here)
    assert e == pytest.approx(w - G / 6, rel=1e-3)
