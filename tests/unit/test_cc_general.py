"""General-order (determinant-based) CC: level 2 = CCSD (PySCF), level 3 with three electrons = full CI, and the
complete level = full CI (PySCF FCI)."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import cc, fci, gto, scf  # noqa: E402

from catrina.engine.cc_general import GeneralCC  # noqa: E402
from catrina.mcscf2c import GASSCF  # noqa: E402


def _ints(mol):
    g = GASSCF(mol, 0, 2 * mol.nao_nr(), mol.nelectron, log=lambda x: None)
    C = g.Cp
    B = g._B(C, C)
    return C.conj().T @ g.h2c @ C, np.einsum("Ppq,Prs->pqrs", B, B)


def test_ccsd_ccsdt_ccsdtq_water_sto3g():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    h, eri = _ints(mol)
    e2 = GeneralCC(h, eri, mol.nelectron, 2, mol.energy_nuc(), log=lambda x: None).kernel()
    assert abs(e2 - cc.CCSD(mf).set(conv_tol=1e-11).run().e_tot) < 1e-9
    efci = fci.FCI(mf).kernel()[0]
    e3 = GeneralCC(h, eri, mol.nelectron, 3, mol.energy_nuc(), log=lambda x: None).kernel()
    e4 = GeneralCC(h, eri, mol.nelectron, 4, mol.energy_nuc(), log=lambda x: None).kernel()
    assert e2 > e3 > efci - 1e-10 and 0 < e3 - efci < 5e-5
    assert abs(e4 - efci) < 1e-9                      # quadruples are complete here (4 virtual spinors)


def test_ccsdt_three_electrons_is_fci():
    mol = gto.M(atom="Li 0 0 0", basis="6-31g", spin=1, verbose=0)
    efci = fci.FCI(scf.ROHF(mol).run(conv_tol=1e-12)).kernel()[0]
    h, eri = _ints(mol)
    e3 = GeneralCC(h, eri, 3, 3, 0.0, log=lambda x: None).kernel()
    assert abs(e3 - efci) < 1e-9
