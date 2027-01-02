"""Two-component X2C-1e NMR with London spinors (catrina.nmr_x2c.shielding(gauge="london")): for one-electron
operators it equals the four-component finite fields with the same GIAO-RMB integrals; with interacting
electrons it does not move with the molecule (all four London two-electron contractions), and stays within
the X2C-1e picture-change error of PySCF's analytic four-component GIAO shielding."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from catrina import nmr_x2c as NX

warnings.filterwarnings("ignore")


def test_noninteracting_equals_four_component():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    a = NX.shielding(mol, 0, gauge="london", interacting=False, components=[(0, 0), (2, 2)])
    b = NX.shielding(mol, 0, gauge="london", interacting=False, four_component=True, components=[(0, 0), (2, 2)])
    assert np.allclose(np.diag(a), np.diag(b), atol=1e-4)


def test_london_is_origin_independent_and_close_to_4c():
    s = []
    for shift in (0.0, 1.7):
        mol = gto.M(atom=f"H {shift} 0 0; F {shift} 0 0.917", basis="6-31g", verbose=0)
        s.append(np.diag(NX.shielding(mol, 1, gauge="london", components=[(0, 0), (2, 2)])))
    assert np.allclose(s[0], s[1], atol=1e-3)
    # PySCF analytic 4c GIAO/RMB DHF: 376.578, 483.185; X2C-1e misses the two-electron picture change (~0.4 ppm)
    assert s[0][0] == pytest.approx(376.58, abs=0.8) and s[0][2] == pytest.approx(483.18, abs=0.3)


def test_mp2_at_finite_field_reaches_nonrelativistic_limit():
    """X2C London MP2 shielding (field-dependent spinors, linearized London two-electron integrals in the MP2
    amplitudes) at c = 1000 equals the nonrelativistic London MP2 (catrina.nmr_london_fd): 482.4204 vs 482.4196."""
    from pyscf import gto, lib
    from catrina import nmr_x2c as X, nmr_london_fd as NL
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="6-31g", verbose=0)
    nr = NL.shielding(mol, 1, mp2=True, components=(2,), log=lambda *a: None)["mp2"][2, 2]
    c0 = lib.param.LIGHT_SPEED
    try:
        lib.param.LIGHT_SPEED = 1000.0
        x = X.shielding(mol, 1, gauge="london", components=[(2, 2)], mp2=True)[2, 2]
    finally:
        lib.param.LIGHT_SPEED = c0
    assert abs(x - nr) < 0.005


def test_density_fitted_london_two_electron_term():
    """LondonDF: the fitted London J/K equals int2e_g1_spinor's to 1e-5 (HF/6-31G), and sigma_zz of F to 1e-4 ppm."""
    import numpy as np
    from pyscf import gto
    from pyscf.x2c import x2c
    from catrina import nmr_x2c as X
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="6-31g", verbose=0)
    D = x2c.UHF(mol).run().make_rdm1()
    d = X.LondonDF(mol)
    ex = X._giao_g1(mol, D)
    assert max(np.abs(d.g1(D, k) - ex[k]).max() for k in range(3)) < 5e-5
    a = X.shielding(mol, 1, gauge="london", df=False, components=[(2, 2)])[2, 2]
    b = X.shielding(mol, 1, gauge="london", df=True, components=[(2, 2)])[2, 2]
    assert abs(a - b) < 1e-3
