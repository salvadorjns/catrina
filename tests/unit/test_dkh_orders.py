"""Douglas-Kroll-Hess of arbitrary order (catrina.dkh.dkh_arbitrary): closed formulas of DKH1/DKH2 reproduced,
and the one-electron spectrum converges to the exact decoupling (SFX2C) of the same basis as the order grows."""
import numpy as np
import pytest
import scipy.linalg as sl
from pyscf import gto

from catrina import dkh
from catrina.scf_native import _one_electron_basis

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def water_prim():
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    return mol.decontract_basis(aggregate=True)[0]


@pytest.mark.parametrize("order", [1, 2])
def test_matrix_algebra_reproduces_closed_formulas(water_prim, order):
    a = dkh.dkh_hcore(water_prim, order)
    b = dkh.dkh_arbitrary(water_prim, order)
    assert np.abs(a - b).max() < 1e-9 * np.abs(a).max()


def test_spectrum_converges_to_sfx2c(water_prim):
    S = water_prim.intor("int1e_ovlp")
    ex = sl.eigh(_one_electron_basis(water_prim, "sfx2c1e", False)[0], S, eigvals_only=True)
    err = [np.abs(sl.eigh(dkh.dkh_arbitrary(water_prim, n), S, eigvals_only=True) - ex).max() for n in (2, 3, 4, 5)]
    assert err[0] > 1e-3 and err[-1] < 1e-8 and all(b < a for a, b in zip(err, err[1:]))


def test_hydrogen_like_mercury_against_dirac():
    """1s of Hg79+ (point nucleus, 40 s primitives): exact Dirac -2:(sqrt(1-(Z/c)^2)-1)c^2. DKH oscillates
    toward the X2C value; DKH5 is within 0.25 Eh of X2C, DKH2 is 9 Eh off."""
    c, Z = 137.035999084, 80
    m = gto.M(atom="Hg 0 0 0", basis={"Hg": [[0, [e, 1.0]] for e in np.geomspace(0.01, 2e7, 40)]}, charge=79, spin=1,
              verbose=0)
    S = m.intor("int1e_ovlp")
    x2c = sl.eigh(_one_electron_basis(m, "sfx2c1e", False)[0], S, eigvals_only=True)[0]
    e = {n: sl.eigh(dkh.dkh_arbitrary(m, n), S, eigvals_only=True)[0] for n in (2, 5)}
    exact = c * c * (np.sqrt(1 - (Z / c) ** 2) - 1)
    assert abs(x2c - exact) < 0.5
    assert abs(e[2] - x2c) > 5 and abs(e[5] - x2c) < 0.25
