"""Frequency-dependent magnetizability: static limit = PySCF (common gauge), direct = sum over states, poles = TDHF."""
import warnings

import numpy as np
import pytest

pytest.importorskip("pyscf.prop.magnetizability")


def test_magnetizability_omega():
    from pyscf import gto, scf, tdscf
    from pyscf.prop import magnetizability
    from catrina.magresp import MagneticResponse
    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="6-31g*", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = magnetizability.rhf.Magnetizability(mf)
        m.gauge_orig, m.verbose = (0, 0, 0), 0
        ref_dia, ref_para = m.dia((0, 0, 0)), m.para((0, 0, 0))
    R = MagneticResponse(mf)
    assert np.allclose(R.xi_dia, ref_dia, atol=1e-9)
    assert np.allclose(R.para(), ref_para, atol=1e-9)
    for w in (0.05, 0.2):
        assert np.allclose(R.para_sos(w), R.para(w), atol=1e-11)
    om, _ = R.states()
    td = tdscf.TDHF(mf)
    td.nstates, td.verbose = 4, 0
    td.kernel()
    assert np.allclose(om[:4], td.e, atol=1e-8)
    # below the first pole the paramagnetic part grows with omega
    assert np.trace(R.para(0.3)) > np.trace(R.para(0.0))
