"""Seniority-zero geminal wave functions (catrina.geminals): OO-DOCI is FCI for two electrons and its orbital
gradient is the derivative of its energy; the Kramers-paired spinor DOCI is the two-component FCI for two electrons
in the natural spinors, and the spatial DOCI in the nonrelativistic limit."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_oo_doci_two_electrons_is_fci():
    from pyscf import fci, gto, scf
    from catrina import geminals as G
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="bohr", basis="6-31g**", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    r = G.oo_doci(mf, tol=1e-7)
    assert r["converged"] and r["e_tot"] == pytest.approx(fci.FCI(mf).kernel()[0], abs=1e-9)
    assert r["e_tot"] < r["e_doci_initial"] - 1e-4


def test_orbital_gradient_is_the_energy_derivative():
    from pyscf import gto, scf
    from scipy.linalg import expm
    from catrina import geminals as G
    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", unit="bohr", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C, n = mf.mo_coeff, mf.mo_coeff.shape[1]
    h, g, ec = G._mo_integrals(mf, C, 0)
    e, v, confs = G.doci_mo(h, g, 2, ec)
    g1, Gm = G.doci_rdms(v, confs, n)
    assert np.einsum("pq,pq", h, g1) + 0.5 * np.einsum("pqrs,pqrs", g, Gm) + ec == pytest.approx(e, abs=1e-10)
    F = h @ g1 + np.einsum("prst,qrst->pq", g, Gm)
    grad = 2 * (F - F.T)

    def E(k):
        hh, gg, ee = G._mo_integrals(mf, C @ expm(k), 0)
        return G.doci_mo(hh, gg, 2, ee)[0]
    for p, q in ((0, 3), (1, 2), (1, 7), (2, 9)):
        k = np.zeros((n, n))
        k[p, q], k[q, p] = 1e-4, -1e-4
        assert (E(k) - E(-k)) / 2e-4 == pytest.approx(grad[p, q], abs=2e-7)


@pytest.mark.parametrize("atom, basis, charge", [("He 0 0 0", "cc-pvdz", 0), ("Ne 0 0 0", "sto-3g", 8)])
def test_spinor_doci_natural_spinors_is_two_component_fci(atom, basis, charge):
    from pyscf import gto, x2c
    from catrina import geminals as G
    mol = gto.M(atom=atom, basis=basis, charge=charge, verbose=0)
    mf = x2c.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    S = mol.intor("int1e_ovlp_spinor")
    U, B = G.kramers_pairs(mol, mf.mo_coeff, mf.mo_energy, S)
    Cp = np.hstack([U, B])
    assert np.abs(Cp.conj().T @ S @ Cp - np.eye(Cp.shape[1])).max() < 1e-6
    assert np.abs(G.time_reversal(mol, G.time_reversal(mol, U)) + U).max() < 1e-12       # K^2 = -1
    h, eri = G.x2c_spinor_integrals(mol, U, B, mf.get_hcore())
    efci, D = G.two_electron_spinor_fci(h, eri)
    occ, W = np.linalg.eigh(D)
    U2, B2 = G.kramers_pairs(mol, Cp @ W[:, ::-1], -occ[::-1], S, tol=1e-5)
    h2, eri2 = G.x2c_spinor_integrals(mol, U2, B2, mf.get_hcore())
    assert G.spinor_doci(h2, eri2, 1)[0] == pytest.approx(efci, abs=1e-9)


def test_spinor_doci_nonrelativistic_limit_is_spatial_doci():
    """Six H atoms (no degenerate orbitals), nonrelativistic spinor Hamiltonian: three Kramers pairs = DOCI."""
    from pyscf import gto, scf, x2c
    from catrina import geminals as G
    mol = gto.M(atom="H 0 0 0; H 0 0 1.6; H 2.1 0 0; H 2.1 0 1.6; H 4.0 0.3 0.2; H 4.1 0.2 1.7", unit="bohr",
                basis="6-31g", verbose=0)
    hnr = mol.intor("int1e_kin_spinor") + mol.intor("int1e_nuc_spinor")
    mf = x2c.RHF(mol)
    mf.get_hcore = lambda *a, **k: hnr
    mf.conv_tol = 1e-12
    mf.kernel()
    U, B = G.kramers_pairs(mol, mf.mo_coeff, mf.mo_energy, mol.intor("int1e_ovlp_spinor"))
    h, eri = G.x2c_spinor_integrals(mol, U, B, hnr)
    rh = scf.RHF(mol).run(conv_tol=1e-12)
    h1, g, ec = G._mo_integrals(rh, rh.mo_coeff, 0)
    assert G.spinor_doci(h, eri, 3, mol.energy_nuc())[0] == pytest.approx(G.doci_mo(h1, g, 3, ec)[0], abs=1e-9)


def test_kramers_restricted_oo_spinor_doci():
    """Kramers-restricted orbital optimization of the spinor DOCI: analytic gradient = finite differences along
    the generators; for two electrons (He) the optimized pair function is the two-component FCI."""
    from pyscf import gto, x2c
    from scipy.linalg import expm
    from catrina import geminals as G
    mol = gto.M(atom="He 0 0 0", basis="cc-pvdz", verbose=0)
    mf = x2c.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    hc = mf.get_hcore()
    U, B = G.kramers_pairs(mol, mf.mo_coeff, mf.mo_energy, mol.intor("int1e_ovlp_spinor"))
    n = U.shape[1]
    h, eri = G.x2c_spinor_integrals(mol, U, B, hc)
    e, v, confs = G.spinor_doci(h, eri, 1)
    g1, Gm = G.spinor_doci_rdms(v, confs, n)
    assert np.real(np.einsum("uv,uv", h, g1) + 0.5 * np.einsum("uvwx,uvwx", G._phys(eri), Gm)) == pytest.approx(e, abs=1e-12)
    W = G._orbital_gradient_matrix(h, eri, g1, Gm)
    K = G.kramers_generators(n)[0]
    C = np.hstack([U, B])

    def E(t):
        Cn = C @ expm(t * K)
        hh, ee = G.x2c_spinor_integrals(mol, Cn[:, :n], Cn[:, n:], hc)
        return G.spinor_doci(hh, ee, 1)[0]
    assert (E(1e-5) - E(-1e-5)) / 2e-5 == pytest.approx(np.real(np.sum(W * K)), abs=1e-8)
    r = G.oo_spinor_doci(mol, hc, U, B, 1, tol=1e-7)
    assert r["converged"] and r["e_tot"] == pytest.approx(G.two_electron_spinor_fci(h, eri)[0], abs=1e-9)


@pytest.mark.slow
def test_oo_spinor_doci_light_molecule_equals_spatial_oo_doci():
    """LiH/6-31G (spin-orbit negligible): the Kramers-restricted OO spinor DOCI equals the spatial OO-DOCI on the
    spin-free X2C Hamiltonian to 1e-7 Eh."""
    from pyscf import gto, scf, x2c
    from pyscf.x2c import sfx2c1e
    from catrina import geminals as G
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
    mf = x2c.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    U, B = G.kramers_pairs(mol, mf.mo_coeff, mf.mo_energy, mol.intor("int1e_ovlp_spinor"))
    r = G.oo_spinor_doci(mol, mf.get_hcore(), U, B, 2, mol.energy_nuc(), tol=1e-6, max_iter=3000)
    rs = sfx2c1e.sfx2c1e(scf.RHF(mol))
    rs.conv_tol = 1e-12
    rs.run()
    assert r["converged"] and r["e_tot"] == pytest.approx(G.oo_doci(rs, tol=1e-6)["e_tot"], abs=1e-7)
