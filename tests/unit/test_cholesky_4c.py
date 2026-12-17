"""Pivoted Cholesky decomposition of the four-component Dirac-Coulomb integrals (spinor pair space)."""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from catrina import integrals_lowrank as lr
from catrina.engine import correlated as corr


@pytest.fixture(scope="module")
def water_dhf():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
    d = scf.DHF(mol); d.kernel()
    return mol, d


@pytest.mark.parametrize("tau", [1e-6, 1e-9])
def test_mo_integrals_equal_exact_no_pair(water_dhf, tau):
    mol, d = water_dhf
    n2c = mol.nao_2c()
    C = d.mo_coeff[:, n2c:n2c + 16]
    ref = corr.nopair_eri(mol, C, lib.param.LIGHT_SPEED)
    V, info = lr.spinor_cholesky(mol, tau)
    eri = lr.spinor_mo_eri_from_cholesky(V, C, C, C, C)
    assert info["max_residual_diagonal"] < tau
    assert np.abs(eri - ref).max() < 20 * tau
    # compression: the vectors span far fewer directions than the 2 n2c^2 spinor pairs
    assert info["n_vectors"] < 0.1 * info["n_pairs"]


def test_dhf_energy_from_cholesky_integrals(water_dhf):
    """E(DHF) rebuilt from h and the Cholesky MO integrals of the occupied spinors."""
    mol, d = water_dhf
    n2c = mol.nao_2c()
    occ = d.mo_coeff[:, n2c:n2c + mol.nelectron]
    V, _ = lr.spinor_cholesky(mol, 1e-10)
    eri = lr.spinor_mo_eri_from_cholesky(V, occ, occ, occ, occ)
    h = occ.conj().T @ d.get_hcore() @ occ
    e = np.trace(h).real + 0.5 * (np.einsum("iijj", eri) - np.einsum("ijji", eri)).real + mol.energy_nuc()
    assert abs(e - d.e_tot) < 1e-8
