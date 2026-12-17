"""IC-CASPT2 (spinor, determinant space) against PySCF 2.15 mrpt.caspt2 (spin-adapted IC-CASPT2, IPEA 0)."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, mcscf, scf  # noqa: E402

pc = pytest.importorskip("pyscf.mrpt.caspt2")

from catrina.caspt2 import caspt2_from_gasscf, ic_caspt2  # noqa: E402
from catrina.mcscf2c import GASSCF  # noqa: E402


def _spin_orbital(mol, mf, C):
    n = C.shape[1]
    h = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n)
    hs = np.zeros((2 * n, 2 * n)); es = np.zeros((2 * n,) * 4)
    hs[0::2, 0::2] = h; hs[1::2, 1::2] = h
    for a in (0, 1):
        for b in (0, 1):
            es[a::2, a::2, b::2, b::2] = eri
    return hs, es


def _reference(mc):
    pt = pc.CASPT2(mc); pt.conv_tol = 1e-12; pt.conv_tol_normt = 1e-10; pt.max_cycle = 200; pt.verbose = 0
    return pt.kernel()[1]


def test_caspt2_lih_equals_pyscf_and_own_casscf():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 2, 2); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
    ref = _reference(mc)
    hs, es = _spin_orbital(mol, mf, mc.mo_coeff)
    r = ic_caspt2(hs, es, 2 * mc.ncore, 4, 2, ecore=mol.energy_nuc(), log=lambda x: None)
    assert abs(r["E0"] - mc.e_tot) < 1e-9 and abs(r["E2"] - ref) < 1e-8
    g = GASSCF(mol, 2, 4, 2, log=lambda x: None)
    g.kernel(gtol=1e-8)
    assert abs(caspt2_from_gasscf(g, log=lambda x: None)["E2"] - ref) < 2e-8


@pytest.mark.slow
def test_caspt2_water_cas44():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 4, 4); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
    ref = _reference(mc)
    hs, es = _spin_orbital(mol, mf, mc.mo_coeff)
    r = ic_caspt2(hs, es, 2 * mc.ncore, 8, 4, ecore=mol.energy_nuc(), log=lambda x: None)
    assert abs(r["E2"] - ref) < 1e-8
