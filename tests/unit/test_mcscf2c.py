"""Own two-component CASSCF/RASSCF (GAS) and SC-NEVPT2 against PySCF (CASSCF, SC-NEVPT2) and against the
full-CI Hamiltonian projected on the RAS determinant space."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, gto, mcscf, mrpt, scf  # noqa: E402
from pyscf.fci import cistring  # noqa: E402

from catrina.mcscf2c import GASSCF, ras_spaces  # noqa: E402
from catrina.nevpt2 import nevpt2_from_gasscf, sc_nevpt2  # noqa: E402


def _water():
    return gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)


def test_casscf_equals_pyscf():
    mol = _water()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 4, 4); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
    g = GASSCF(mol, 6, 8, 4, log=lambda x: None)
    g.kernel(gtol=1e-7)
    assert g.converged and abs(g.e_tot - mc.e_tot) < 1e-9


def test_rasci_equals_projected_fci_and_rasscf_gradient():
    mol = _water()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ncas, nel = 6, 4
    g = GASSCF(mol, 6, 12, nel, spaces=ras_spaces(4, 4, 4, 4, 2, 1), log=lambda x: None)
    e_own = g.evaluate(g.Cp, g.Cn, gradient=False)["E"]
    mc = mcscf.CASCI(mf, ncas, nel)
    h1, ecore = mc.get_h1eff()
    h2 = ao2mo.restore(1, mc.get_h2eff(), ncas)
    strs = cistring.make_strings(range(ncas), 2)
    na = len(strs)
    eri = fci.direct_spin1.absorb_h1e(h1, h2, ncas, (2, 2), .5)
    Hf = np.zeros((na * na, na * na))
    for k in range(na * na):
        v = np.zeros(na * na); v[k] = 1
        Hf[:, k] = fci.direct_spin1.contract_2e(eri, v.reshape(na, na), ncas, (2, 2)).ravel()

    def nin(s, orbs):
        return sum((int(s) >> o) & 1 for o in orbs)
    keep = [ia * na + ib for ia, sa in enumerate(strs) for ib, sb in enumerate(strs)
            if nin(sa, [0, 1]) + nin(sb, [0, 1]) >= 2 and nin(sa, [4, 5]) + nin(sb, [4, 5]) <= 1]
    ref = np.linalg.eigvalsh(Hf[np.ix_(keep, keep)])[0] + ecore
    assert abs(e_own - ref) < 1e-10
    # orbital gradient (incl. rotations between RAS subspaces) against finite differences
    el, ep = g._pairs()
    res = g.evaluate(g.Cp, g.Cn)
    gv = g._grad_vec(res["G"], el + ep)
    d = np.random.default_rng(0).standard_normal(gv.size); d /= np.linalg.norm(d)
    h = 1e-4
    assert abs((g.energy_at(h * d) - g.energy_at(-h * d)) / (2 * h) - gv @ d) < 1e-8


@pytest.mark.slow
def test_sc_nevpt2_equals_pyscf():
    mol = _water()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 4, 4); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
    ref = mrpt.NEVPT(mc).kernel()
    C = mc.mo_coeff; n = C.shape[1]
    h = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n)
    hs = np.zeros((2 * n, 2 * n)); es = np.zeros((2 * n,) * 4)
    hs[0::2, 0::2] = h; hs[1::2, 1::2] = h
    for a in (0, 1):
        for b in (0, 1):
            es[a::2, a::2, b::2, b::2] = eri
    r = sc_nevpt2(hs, es, 6, 8, 4, ecore=mol.energy_nuc(), labels=np.arange(2 * n) // 2, log=lambda x: None)
    assert abs(r["E0"] - mc.e_tot) < 1e-9 and abs(r["E2"] - ref) < 2e-8


def test_sc_nevpt2_small_from_own_casscf():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 2, 2); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
    ref = mrpt.NEVPT(mc).kernel()
    g = GASSCF(mol, 2, 4, 2, log=lambda x: None)
    g.kernel(gtol=1e-8)
    assert abs(g.e_tot - mc.e_tot) < 1e-9
    r = nevpt2_from_gasscf(g, log=lambda x: None)          # Kramers/spin-pair labels from degeneracy
    assert abs(r["E2"] - ref) < 1e-7
