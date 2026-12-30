"""Finite-field X2C NMR (experimental): the one-electron parts that are verified."""
import warnings

import numpy as np
import pytest

pytest.importorskip("pyscf.prop.nmr.dhf")
warnings.filterwarnings("ignore")


def test_one_electron_x2c_equals_four_component_and_pyscf():
    """Non-interacting electrons, HF/STO-3G, common gauge at F: the 4c finite-field shielding = PySCF's analytic
    4c response, and the field-dependent X2C decoupling = 4c (X2C is exact for one electron), to 3e-3 ppm."""
    from pyscf import gto, scf
    from pyscf.scf import hf
    from catrina import nmr4c, nmr_x2c as X
    old = hf.remove_overlap_zero_eigenvalue
    hf.remove_overlap_zero_eigenvalue = False
    try:
        mol = gto.M(atom="F 0 0 0; H 0 0 0.92", basis="sto-3g", verbose=0)
        O = mol.atom_coord(0)
        mf = scf.DHF(mol)
        mf.verbose = 0
        mf.get_veff = lambda mol_=None, dm=None, *a, **k: np.zeros_like(np.asarray(dm))
        mf.kernel()
        ref = nmr4c.shielding_pyscf(mf, gauge=tuple(O), noninteracting=True)[0]
        comps = [(0, 0), (2, 2), (0, 1)]
        s4 = X.shielding(mol, 0, O, interacting=False, four_component=True, components=comps)
        s2 = X.shielding(mol, 0, O, interacting=False, components=comps)
    finally:
        hf.remove_overlap_zero_eigenvalue = old
    for b, m in comps:
        assert s4[b, m] == pytest.approx(ref[b, m], abs=3e-3)
        assert s2[b, m] == pytest.approx(s4[b, m], abs=3e-3)
