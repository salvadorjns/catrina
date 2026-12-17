"""Own TDHF/TDDFT (RPA and TDA, singlets and triplets) against PySCF's tdscf."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from catrina.scf_native import NativeSCF
from catrina.tddft import LinearResponse, spectrum

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def mol():
    return gto.M(atom=WATER, basis="6-31g", verbose=0)


@pytest.mark.parametrize("xc", [None, "b3lyp", "camb3lyp"])
@pytest.mark.parametrize("tda", [True, False])
@pytest.mark.parametrize("singlet", [True, False])
def test_excitations_equal_pyscf(mol, xc, tda, singlet):
    s = NativeSCF(mol, "rhf" if xc is None else "rks", xc=xc)
    lr = LinearResponse(s, s.kernel(), singlet=singlet, tda=tda)
    w, f = lr.kernel(5)
    mf = scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else (mf.TDHF() if xc is None else mf.TDDFT())
    td.singlet = singlet; td.nstates = 5; td.conv_tol = 1e-10
    td.kernel()
    assert np.abs(w - td.e).max() < 1e-8
    if singlet:
        assert np.abs(f - td.oscillator_strength()).max() < 1e-7


def test_spectrum_normalization():
    x, eps = spectrum([5.0], [1.0], fwhm_ev=0.4, grid=np.linspace(0, 10, 20001))
    assert abs(np.trapezoid(eps, x) - 28700.0) < 1e-6 * 28700
