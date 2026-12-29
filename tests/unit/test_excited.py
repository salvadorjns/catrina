"""Excited-state minima and emission: analytic TDDFT gradient = finite differences, the minimum is a stationary
point, w_em <= w_ad <= w_abs, and the Einstein A formula reproduces the hydrogen 2p -> 1s rate."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_einstein_a_hydrogen_lyman_alpha():
    from catrina import excited as X
    # exact: w = 3/8 Eh, f(1s->2p) = 0.4162 -> emission f = 0.4162/3 (degeneracy); NIST A = 6.2649e8 s^-1
    assert X.einstein_a(0.375, 0.41620 / 3) == pytest.approx(6.2649e8, rel=2e-3)


def test_excited_state_gradient_and_emission_of_lih():
    from pyscf import gto
    from catrina import excited as X
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.60", basis="6-31g", verbose=0)
    s = X.ExcitedSurface(mol, "hf", state=1, tda=True)
    x = mol.atom_coords().reshape(-1)
    g = s.gradient(x)
    for k in (2, 5):
        d = np.zeros_like(x)
        d[k] = 1e-3
        assert g[k] == pytest.approx((s.energy(x + d) - s.energy(x - d)) / 2e-3, abs=2e-6)
    r = X.emission(mol, "hf", state=1, tda=True)
    assert r["excited_gradient_max"] < 1e-4
    assert r["emission_ev"] <= r["adiabatic_ev"] + 1e-6 <= r["absorption_ev"] + 2e-6
    assert r["stokes_shift_ev"] > 0 and r["radiative_rate_s"] > 0
