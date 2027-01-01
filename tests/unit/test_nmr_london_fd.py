"""London-orbital NMR by finite fields (catrina.nmr_london_fd): HF = PySCF's analytic GIAO; complex MP2 and UHF
energies = independent GHF references; translation invariance; doublet pNMR prefactor."""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from catrina import nmr_london_fd as N

warnings.filterwarnings("ignore")
Q = lambda *a: None                                                              # noqa: E731


def test_hf_equals_pyscf_giao():
    from pyscf.prop import nmr
    mol = gto.M(atom="F 0 0 0; H 0 0 0.917", basis="6-31g", verbose=0)
    ref = nmr.RHF(scf.RHF(mol).run(conv_tol=1e-12)).kernel()
    for nuc in (0, 1):
        s = N.shielding(mol, nuc, mp2=False, components=(0, 2), log=Q)
        assert s["hf"][0, 0] == pytest.approx(ref[nuc][0, 0], abs=3e-3)
        assert s["hf"][2, 2] == pytest.approx(ref[nuc][2, 2], abs=3e-3)


def test_hf_equals_pyscf_giao_with_equal_atoms():
    from pyscf.prop import nmr
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="cc-pvdz", verbose=0)
    ref = nmr.RHF(scf.RHF(mol).run(conv_tol=1e-12)).kernel()
    for nuc in (0, 1):
        s = N.shielding(mol, nuc, mp2=False, log=Q)
        for k in range(3):
            assert s["hf"][k, k] == pytest.approx(ref[nuc][k, k], abs=3e-3)


def test_complex_mp2_and_uhf_energies_against_ghf():
    """At a finite (imaginary) nuclear-moment perturbation the orbitals are complex; the closed-shell MP2 from the
    spatial formula and the open-shell UHF energy equal spin-orbital GHF references built independently."""
    mol = gto.M(atom="F 0 0 0; H 0 0 0.917", basis="6-31g", verbose=0)
    L = N.LondonFD(mol, 0)
    L.set_moment_operators(1.0)
    m = np.array([300.0, 0, 0])
    r = L.energy(np.zeros(3), m, dm0=scf.RHF(mol).run().make_rdm1() / 2)
    h = L.h0 + np.einsum("l,lpq->pq", m, L.hm)
    n = mol.nao
    g = scf.GHF(mol)
    g.get_hcore = lambda *a: np.kron(np.eye(2), h)
    g.conv_tol = 1e-12
    d0 = scf.RHF(mol).run().make_rdm1() / 2
    dm = np.zeros((2 * n, 2 * n), complex)
    dm[:n, :n] = dm[n:, n:] = d0
    g.kernel(dm0=dm)
    assert r["e_hf"] == pytest.approx(g.e_tot, abs=1e-9)
    C, no, e = g.mo_coeff, mol.nelectron, g.mo_energy
    eri = mol.intor("int2e")
    Co, Cv = C[:, :no], C[:, no:]
    ov = sum(np.einsum("pqrs,pi,qa,rj,sb->iajb", eri, Co[s1].conj(), Cv[s1], Co[s2].conj(), Cv[s2], optimize=True)
             for s1 in (slice(0, n), slice(n, 2 * n)) for s2 in (slice(0, n), slice(n, 2 * n)))
    an = ov - ov.transpose(0, 3, 2, 1)
    D = e[:no, None, None, None] - e[None, no:, None, None] + e[None, None, :no, None] - e[None, None, None, no:]
    assert r["e_mp2_corr"] == pytest.approx(0.25 * float(np.real(np.sum(np.abs(an) ** 2 / D))), abs=1e-8)
    nh2 = gto.M(atom="N 0 0 0.140; H 0 0.803 -0.488; H 0 -0.803 -0.488", basis="6-31g", spin=1, verbose=0)
    mf = scf.UHF(nh2).run(conv_tol=1e-12)
    L2 = N.LondonFD(nh2, 0)
    L2.set_moment_operators(1.0)
    ru = L2.energy_uhf(np.zeros(3), np.array([200.0, 0, 0]), dm0=mf.make_rdm1())
    h2 = L2.h0 + 200.0 * L2.hm[0]
    n2 = nh2.nao
    g2 = scf.GHF(nh2)
    g2.get_hcore = lambda *a: np.kron(np.eye(2), h2)
    g2.conv_tol = 1e-12
    da, db = mf.make_rdm1()
    dm2 = np.zeros((2 * n2, 2 * n2), complex)
    dm2[:n2, :n2], dm2[n2:, n2:] = da, db
    g2.kernel(dm0=dm2)
    assert ru["e_hf"] == pytest.approx(g2.e_tot, abs=1e-9)


def test_translation_invariance_mp2():
    a = gto.M(atom="F 0 0 0; H 0 0 0.917", basis="6-31g", verbose=0)
    b = gto.M(atom="F 0.7 -1.1 2.3; H 0.7 -1.1 3.217", basis="6-31g", verbose=0)
    sa = N.shielding(a, 1, components=(0,), log=Q)
    sb = N.shielding(b, 1, components=(0,), log=Q)
    assert sa["mp2"][0, 0] == pytest.approx(sb["mp2"][0, 0], abs=2e-3)


def test_doublet_contact_prefactor():
    """1 MHz of isotropic hyperfine coupling on 1H at 298.15 K (g = g_e) is -26.5 ppm of shielding."""
    from pyscf.data import nist
    S, T = 0.5, 298.15
    pref = -1e6 * nist.PLANCK * 1e6 * nist.BOHR_MAGNETON / (5.58569468 * nist.NUC_MAGNETON) * S * (S + 1) / (
        3 * nist.BOLTZMANN * T) * nist.G_ELECTRON
    assert pref == pytest.approx(-26.5, abs=0.2)


def test_integral_direct_equals_in_memory():
    """The integral-direct two-electron backend (no n^4 arrays; chosen by itself when they do not fit) gives the
    in-memory result, HF and MP2, closed and open shell."""
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="6-31g", verbose=0)
    a = N.shielding(mol, 0, components=(0,), direct=False, log=Q)
    b = N.shielding(mol, 0, components=(0,), direct=True, log=Q)
    assert b["hf"][0, 0] == pytest.approx(a["hf"][0, 0], abs=1e-3)
    assert b["mp2"][0, 0] == pytest.approx(a["mp2"][0, 0], abs=1e-3)
    nh2 = gto.M(atom="N 0 0 0.140; H 0 0.803 -0.488; H 0 -0.803 -0.488", basis="6-31g", spin=1, verbose=0)
    a = N.shielding(nh2, 1, components=(0,), direct=False, log=Q)
    b = N.shielding(nh2, 1, components=(0,), direct=True, log=Q)
    assert b["mp2"][0, 0] == pytest.approx(a["mp2"][0, 0], abs=1e-3)
