"""EOM-CCSD transition properties (own left/right vectors and moments). For two electrons EOM-CCSD is exact, so
excitation energies and oscillator strengths must equal full CI (PySCF FCI transition densities)."""
import numpy as np
import pytest

pytest.importorskip("jax")
pyscf = pytest.importorskip("pyscf")
from pyscf import fci, gto, scf  # noqa: E402

from catrina import correlated_properties as cp  # noqa: E402


def test_two_electron_oscillator_strengths_equal_fci():
    mol = gto.M(atom="H 0 0 0; H 0.3 0.2 0.74", basis="6-31g**", verbose=0)
    out = cp.eom_ccsd_spectrum(mol, nroots=8, log=lambda x: None)
    d = out["diagnostics"]
    # biorthogonality of the left and right EOM vectors: limited by the eigensolver tolerance; 1.1e-8 on a clean
    # install (Python 3.12, its NumPy/OpenBLAS), below 1e-8 in the development checkout
    assert d["ground_orthogonality"] < 1e-8 and d["diag"] < 1e-10 and d["offdiag"] < 5e-8
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ci = fci.FCI(mf); ci.nroots = 6
    es, cs = ci.kernel()
    dip = np.einsum("pi,xpq,qj->xij", mf.mo_coeff, mol.intor("int1e_r"), mf.mo_coeff)
    for k in range(1, 6):
        om = es[k] - es[0]
        sel = np.abs(out["omega"] - om) < 1e-7
        if not sel.any():
            continue
        t = ci.trans_rdm1(cs[0], cs[k], mf.mo_coeff.shape[1], mol.nelec)
        m = np.einsum("xij,ji->x", dip, t)
        assert abs(out["f"][sel].sum() - 2 / 3 * om * m @ m) < 1e-8
    assert np.isclose(out["f"].max(), 0.64500122, atol=1e-7)


def test_transition_dm_reproduces_moments_and_ground_dipole():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    out = cp.eom_ccsd_spectrum(mol, nroots=3, log=lambda x: None)
    T = out["solver"]
    rng = np.random.default_rng(1)
    X = rng.standard_normal((T.cc.nmo, T.cc.nmo)); X = X + X.T
    r, l = T.moments(X)
    g0n, gn0 = T.transition_dm(0)
    assert abs(np.trace(X @ g0n) - r[0]) < 1e-10 and abs(np.trace(X @ gn0) - l[0]) < 1e-10
    # ground expectation = Lambda 1-RDM contraction
    dm1, _ = T.cc.make_rdms()
    assert abs(T.ground_expectation(X) - np.einsum("pq,qp", X, dm1)) < 1e-9
