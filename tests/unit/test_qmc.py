"""FCIQMC and DMC: CATRINA's own stochastic solvers against exact references."""
import numpy as np
import pytest


def _water_sto3g():
    from pyscf import gto, scf, ao2mo, fci
    mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    n = C.shape[1]
    h = C.T @ mf.get_hcore() @ C
    g = ao2mo.restore(1, ao2mo.kernel(mol, C), n)
    return mol, mf, h, g, n


def test_fciqmc_matrix_elements_are_pyscf_fci():
    from pyscf.fci import cistring, direct_spin1
    from catrina import fciqmc as Q
    _, _, h, g, n = _water_sto3g()
    for na, nb in ((5, 5), (6, 4)):
        sa, sb = cistring.make_strings(range(n), na), cistring.make_strings(range(n), nb)
        dim = len(sa) * len(sb)
        h2 = direct_spin1.absorb_h1e(h, g, n, (na, nb), .5)
        o1, o2 = np.empty(n, np.int64), np.empty(n, np.int64)
        for k in range(0, dim, 7):
            v = np.zeros(dim)
            v[k] = 1
            col = direct_spin1.contract_2e(h2, v.reshape(len(sa), len(sb)), n, (na, nb)).ravel()
            mine = [Q._element(np.int64(sa[k // len(sb)]), np.int64(sb[k % len(sb)]), np.int64(sa[x // len(sb)]),
                               np.int64(sb[x % len(sb)]), n, h, g, o1, o2) for x in range(dim)]
            assert np.allclose(col, mine, atol=1e-12)


def test_fciqmc_reaches_fci():
    from pyscf import fci
    from catrina import fciqmc as Q
    mol, mf, h, g, n = _water_sto3g()
    efci = fci.direct_spin1.kernel(h, g, n, 10, ecore=mol.energy_nuc())[0]
    q = Q.FCIQMC(h, g, n, (5, 5), ecore=mol.energy_nuc(), target=5000, n_add=0.0, seed=1, log=lambda *a: None)
    q.kernel(40000)
    assert abs(q.e_proj - efci) < 4 * q.e_proj_error + 5e-5
    assert abs(q.e_shift - efci) < 4 * q.e_shift_error + 1e-4


def test_dmc_local_energy_and_helium():
    from pyscf import gto, scf
    from catrina import dmc
    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run()
    T = dmc.SlaterJastrow(mf, b=1.3, c=8 * mol.atom_charges())
    R = dmc._initial(T, 3, np.random.default_rng(1))
    lp, sg, g, el = T.evaluate(R)
    h, lap, gfd = 1e-4, np.zeros(3), np.zeros_like(g)
    for i in range(T.N):
        for k in range(3):
            Rp, Rm = R.copy(), R.copy()
            Rp[:, i, k] += h
            Rm[:, i, k] -= h
            lpp, lpm = T.evaluate(Rp)[0], T.evaluate(Rm)[0]
            gfd[:, i, k] = (lpp - lpm) / (2 * h)
            lap += (np.exp(lpp - lp) + np.exp(lpm - lp) - 2) / h ** 2
    iu, ju = np.triu_indices(T.N, 1)
    V = (-np.sum(T.Z / np.linalg.norm(R[:, :, None] - T.RA[None, None], axis=-1), axis=(1, 2)) + T.vnn
         + np.sum(1 / np.linalg.norm(R[:, iu] - R[:, ju], axis=-1), axis=1))
    assert np.allclose(g, gfd, atol=1e-5)
    assert np.allclose(el, -0.5 * lap + V, atol=1e-4)
    # helium: nodeless, so DMC is exact (-2.903724 Eh) within the statistics and the tau -> 0 extrapolation
    he = scf.RHF(gto.M(atom="He 0 0 0", basis="cc-pvtz", verbose=0)).run()
    r = dmc.run(he, taus=(0.02, 0.01, 0.005), walkers=500, steps=1200, seed=3, log=lambda *a: None)
    assert r["e_vmc"] > -2.9037
    assert abs(r["e_dmc_extrapolated"] - (-2.903724)) < 4 * r["e_dmc_extrapolated_error"] + 1e-3
