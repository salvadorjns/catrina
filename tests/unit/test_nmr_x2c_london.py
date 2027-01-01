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
