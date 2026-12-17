"""Correlated (MP2/CCSD) energies and orbital-relaxed dipoles from CATRINA's own GHF + spinor CCSD, checked
against independent PySCF references (GCCSD energy; RCCSD finite-field dipole with the field in h)."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, scf, cc  # noqa: E402

from catrina import correlated_properties as cp  # noqa: E402


def _water():
    return gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)


def _pyscf_ccsd_energy(mol, F=None):
    mf = scf.RHF(mol)
    if F is not None:
        h = mf.get_hcore() + np.einsum("k,kij->ij", F, mol.intor("int1e_r"))
        mf.get_hcore = lambda *a: h
    mf.conv_tol = 1e-12
    mf.kernel()
    c = cc.RCCSD(mf); c.conv_tol = 1e-11; c.kernel()
    e = c.e_tot
    if F is not None:
        e -= float(np.dot(F, mol.atom_charges() @ mol.atom_coords()))
    return e


def test_ccsd_energy_matches_pyscf():
    mol = _water()
    e = cp.correlated_energy(mol, "ccsd")
    assert abs(e - _pyscf_ccsd_energy(mol)) < 1e-8


def test_mp2_energy_matches_pyscf():
    from pyscf import mp
    mol = _water()
    mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
    ref = mp.MP2(mf).kernel()[0] + mf.e_tot
    assert abs(cp.correlated_energy(mol, "mp2") - ref) < 1e-8


@pytest.mark.slow
def test_relaxed_ccsd_dipole_matches_finite_field_reference():
    mol = _water()
    mu = cp.relaxed_dipole(mol, "ccsd")
    h = 1e-3
    ref = -(_pyscf_ccsd_energy(mol, np.array([0, 0, h])) - _pyscf_ccsd_energy(mol, np.array([0, 0, -h]))) / (2 * h)
    assert abs(mu[2] - ref) < 1e-6
    assert np.allclose(mu[:2], 0, atol=1e-6)
    mu_u = cp.unrelaxed_ccsd_dipole(mol)
    assert abs(mu_u[2] - mu[2]) > 1e-3          # orbital relaxation is visible
    assert abs(mu_u[2] - mu[2]) < 2e-2


@pytest.mark.slow
def test_analytic_zvector_dipole_matches_extrapolated_finite_field():
    """Analytic Z-vector CCSD dipole = Richardson-extrapolated PySCF RCCSD finite-field dipole (error O(h^4))."""
    mol = _water()
    mu = cp.relaxed_dipole_analytic(mol)
    d = {}
    for h in (1e-3, 5e-4):
        d[h] = -(_pyscf_ccsd_energy(mol, np.array([0, 0, h])) - _pyscf_ccsd_energy(mol, np.array([0, 0, -h]))) / (2 * h)
    ref = (4 * d[5e-4] - d[1e-3]) / 3
    assert abs(mu[2] - ref) < 2e-8
    assert np.allclose(mu[:2], 0, atol=1e-8)
