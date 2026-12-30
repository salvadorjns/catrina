"""Orbital NMR shielding of open shells (UHF/UKS, GIAO): equals PySCF's UHF/UKS NMR (an independent CPHF and
integral assembly) and, for a closed shell run unrestricted, the RHF tensor."""
import numpy as np
import pytest

pytest.importorskip("pyscf.prop.nmr")
from pyscf import dft, gto, scf  # noqa: E402

from catrina import nmr  # noqa: E402
from catrina.scf_native import NativeSCF  # noqa: E402

NH2 = "N 0 0 0; H 0 0.8 0.6; H 0 -0.8 0.6"


def _gen_vind(mf, mo_coeff, mo_occ):
    """PySCF 2.15's UHF-NMR response stacks (3, nmo, n_alpha) with (3, nmo, n_beta) along the wrong axis and
    fails whenever n_alpha != n_beta; this is the same response with the blocks flattened first."""
    vresp = mf.gen_response(hermi=2)
    oa, ob = mo_coeff[0][:, mo_occ[0] > 0], mo_coeff[1][:, mo_occ[1] > 0]
    na, nb, nmo = oa.shape[1], ob.shape[1], mo_coeff[0].shape[1]

    def vind(mo1):
        a = mo1[:, :na * nmo].reshape(-1, nmo, na)
        b = mo1[:, na * nmo:].reshape(-1, nmo, nb)
        dm = np.asarray(([d - d.conj().T for d in (mo_coeff[0] @ x @ oa.T.conj() for x in a)],
                         [d - d.conj().T for d in (mo_coeff[1] @ x @ ob.T.conj() for x in b)]))
        v = vresp(dm)
        va = np.asarray([mo_coeff[0].T.conj() @ x @ oa for x in v[0]]).reshape(len(a), -1)
        vb = np.asarray([mo_coeff[1].T.conj() @ x @ ob for x in v[1]]).reshape(len(b), -1)
        return np.hstack((va, vb)).ravel()
    return vind


@pytest.mark.parametrize("method, xc, tol", [("uhf", None, 1e-3), ("uks", "pbe0", 1e-3)])
def test_open_shell_shielding_equals_pyscf(monkeypatch, method, xc, tol):
    from pyscf.prop.nmr import uhf as NU, uks as NK
    monkeypatch.setattr(NU, "gen_vind", _gen_vind)
    mol = gto.M(atom=NH2, basis="6-31g", spin=1, verbose=0)
    s = NativeSCF(mol, method, "nr", xc, conv=1e-11)
    r = s.kernel()
    if method == "uhf":
        mf = scf.UHF(mol).run(conv_tol=1e-11)
        ref = NU.NMR(mf).kernel()
    else:
        mf = dft.UKS(mol)
        mf.xc = xc
        mf.run(conv_tol=1e-11)
        assert abs(mf.e_tot - r.e_tot) < 1e-8
        ref = NK.NMR(mf).kernel()
    assert np.abs(nmr.shielding(s, r) - ref).max() < tol


def test_closed_shell_unrestricted_equals_restricted():
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0)
    su, sr = NativeSCF(mol, "uhf", "nr", None, conv=1e-11), NativeSCF(mol, "rhf", "nr", None, conv=1e-11)
    ru, rr = su.kernel(), sr.kernel()
    assert np.abs(nmr.shielding(su, ru) - nmr.shielding(sr, rr)).max() < 1e-8
