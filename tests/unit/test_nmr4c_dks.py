"""Four-component DKS NMR (catrina.nmr4c_dks): DHF limit, nonrelativistic limit, translation invariance, isotropy."""
import warnings

import numpy as np
import pytest

pytest.importorskip("pyscf.prop.nmr.dhf")
pytest.importorskip("mcfun")
warnings.filterwarnings("ignore")


@pytest.fixture
def keep_linear_dependence():
    from pyscf.scf import hf
    old = hf.remove_overlap_zero_eigenvalue
    hf.remove_overlap_zero_eigenvalue = False
    yield
    hf.remove_overlap_zero_eigenvalue = old


def _dks(atom, xc, basis="6-31g"):
    from pyscf import gto
    from pyscf.dft import dks
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = dks.RDKS(mol)
    mf.xc, mf.conv_tol = xc, 1e-11
    mf.grids.level = 5
    mf.kernel()
    mf.collinear = "mcol"
    return mf


def test_dhf_limit_is_pyscf():
    """No XC and the full exchange: the same tensors as pyscf.prop.nmr.dhf (1e-9 ppm)."""
    from pyscf import gto, scf
    from pyscf.prop.nmr import dhf as N
    from catrina.nmr4c_dks import DKSNMR
    mf = scf.DHF(gto.M(atom="F 0 0 0; H 0 0 0.92", basis="sto-3g", verbose=0)).run(conv_tol=1e-11)
    o = N.NMR(mf)
    o.verbose = 0
    assert np.abs(np.asarray(DKSNMR(mf).shielding()) - np.asarray(o.kernel())).max() < 1e-9


@pytest.mark.slow
@pytest.mark.parametrize("xc", ["lda,vwn", "pbe"])
def test_nonrelativistic_limit(keep_linear_dependence, xc):
    """HF/6-31G: 4c DKS -> nonrelativistic GIAO RKS as 1/c^2 (LDA 1.586 -> 0.0300 -> 2.7e-4 ppm for c = 137, 1e3,
    1e4; PBE 1.681 -> 0.0318), which checks the XC terms of the London basis, LDA and GGA."""
    from pyscf import dft, lib
    from pyscf.prop.nmr import rks as RK
    from catrina.nmr4c_dks import DKSNMR
    from pyscf import gto
    mol = gto.M(atom="F 0 0 0; H 0 0 0.92", basis="6-31g", verbose=0)
    nr = dft.RKS(mol)
    nr.xc, nr.conv_tol = xc, 1e-11
    nr.grids.level = 5
    nr.kernel()
    o = RK.NMR(nr)
    o.verbose = 0
    ref = np.asarray(o.kernel())
    c0 = lib.param.LIGHT_SPEED
    dev = []
    try:
        for c in (c0, 1e3):
            lib.param.LIGHT_SPEED = c
            dev.append(np.abs(np.asarray(DKSNMR(_dks("F 0 0 0; H 0 0 0.92", xc)).shielding()) - ref).max())
    finally:
        lib.param.LIGHT_SPEED = c0
    assert dev[0] > 1.0
    assert dev[0] / dev[1] == pytest.approx((1e3 / c0) ** 2, rel=0.05)


@pytest.mark.slow
def test_translation_invariance_and_atom_isotropy():
    """London orbitals: moving the molecule changes nothing (1.4e-7 ppm), which would fail if a basis-derivative
    term were missing; Ne is isotropic with the multicollinear kernel."""
    from catrina.nmr4c_dks import DKSNMR
    a = np.asarray(DKSNMR(_dks("F 0 0 0; H 0 0 0.92", "lda,vwn")).shielding())
    b = np.asarray(DKSNMR(_dks("F 1.5 -1.0 2.0; H 1.5 -1.0 2.92", "lda,vwn")).shielding())
    assert np.abs(a - b).max() < 1e-5
    t = np.asarray(DKSNMR(_dks("Ne 0 0 0", "lda,vwn")).shielding())[0]
    assert np.allclose(t, t[0, 0] * np.eye(3), atol=1e-6)
