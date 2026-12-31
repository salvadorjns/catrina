"""Native four-component DHF in a scalar basis (catrina.dirac_ukb): restricted to RKB it equals PySCF's DHF
(Dirac-Coulomb and Dirac-Coulomb-Gaunt) and its common-gauge RKB shielding; with UKB the shielding is of magnetic-
balance quality (close to PySCF's RMB/GIAO value) and the Gaunt term enters self-consistently."""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from catrina import dirac_ukb as U

warnings.filterwarnings("ignore")


def test_native_rkb_equals_pyscf_dirac_coulomb_and_shielding():
    mol = gto.M(atom="Ne 0 0 0", basis="cc-pvdz", verbose=0)
    mf = scf.DHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    d = U.DiracUKB(mol, restrict="rkb")
    assert d.kernel() == pytest.approx(mf.e_tot, abs=1e-8)
    s, _ = U.shielding(mol, 0, restrict="rkb", components=(2,))
    assert s[2, 2] == pytest.approx(755.632, abs=0.01)            # PySCF analytic common-gauge RKB


@pytest.mark.slow
def test_native_gaunt_equals_pyscf_and_ukb_shielding():
    mol = gto.M(atom="Ne 0 0 0", basis="cc-pvdz", verbose=0)
    mf = scf.DHF(mol)
    mf.with_gaunt, mf.conv_tol = True, 1e-11
    mf.kernel()
    d = U.DiracUKB(mol, gaunt=True, restrict="rkb")
    assert d.kernel() == pytest.approx(mf.e_tot, abs=1e-8)
    s0, _ = U.shielding(mol, 0, gaunt=False, restrict="rkb", components=(2,))
    s1, _ = U.shielding(mol, 0, gaunt=True, restrict="rkb", components=(2,))
    assert s1[2, 2] - s0[2, 2] == pytest.approx(0.0501, abs=1e-3)   # = finite field on PySCF's DHF+Gaunt
    m2 = gto.M(atom="Ne 0 0 0", basis="unc-cc-pvdz", verbose=0)
    su, _ = U.shielding(m2, 0, restrict="ukb", components=(2,))
    assert su[2, 2] == pytest.approx(558.126, abs=1.0)              # PySCF GIAO/RMB, same basis
