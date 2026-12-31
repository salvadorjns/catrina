"""THC-CCSD: the LS-THC ladder against the CCSD with the ladder from the same density-fitting vectors."""
import numpy as np
import pytest
from pyscf import gto

from catrina import thc
from catrina.engine.ccsd_factorized import FactorizedCCSD


def _run(mol, two_component, npts):
    C, nocc, h, ecore, _ = thc.reference(mol, two_component=two_component, log=lambda *a: None)
    B = thc._df_vectors(mol, C)
    ref = FactorizedCCSD(h, B, B, nocc, ecore, log=lambda s: None)
    ref.kernel(conv=1e-10)
    v = np.arange(nocc, C.shape[1])
    out = []
    for n in npts:
        X, Z, _ = thc.ls_thc(mol, C, v, B, npts=n, log=lambda s: None)
        m = thc.THCCCSD(h, B, nocc, X, Z, ecore, log=lambda s: None)
        m.kernel(conv=1e-10)
        out.append((m.e_corr - ref.e_corr, m.e_corr_imag))
    return ref, out


def test_thc_ccsd_water_converges_to_df_ccsd():
    mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="6-31g", verbose=0)
    ref, out = _run(mol, False, (30, 60, None))
    errs = [abs(e) for e, _ in out]
    assert errs[-1] < 1e-8 and errs[1] < errs[0]
    # the ladder intermediate replaces the v^4 tensor
    assert ref.memory_mb()["dense_nmo4_would_be"] > 0


@pytest.mark.slow
def test_thc_ccsd_x2c_spinors_hbr():
    """Complex X2C-1e spinors of HBr/cc-pVDZ (the argon core of Br frozen, 40 virtual spinors): 250 THC points."""
    mol = gto.M(atom="H 0 0 0; Br 0 0 1.414", basis="cc-pvdz", verbose=0)
    C, nocc, h, ecore, _ = thc.reference(mol, two_component=True, nvirt=40, log=lambda *a: None)
    B = thc._df_vectors(mol, C)
    ref = FactorizedCCSD(h, B, B, nocc, ecore, log=lambda s: None)
    ref.kernel(conv=1e-10)
    X, Z, _ = thc.ls_thc(mol, C, np.arange(nocc, C.shape[1]), B, npts=250, log=lambda s: None)
    m = thc.THCCCSD(h, B, nocc, X, Z, ecore, log=lambda s: None)
    m.kernel(conv=1e-10)
    assert abs(m.e_corr - ref.e_corr) < 1e-9 and abs(m.e_corr_imag) < 1e-10
