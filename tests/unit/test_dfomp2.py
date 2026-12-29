"""DF-OMP2: = PySCF DF-MP2 at the HF orbitals, exact orbital gradient, = spin-orbital OMP2 up to the DF error;
pp-RPA: PySCF's spin-adapted DF route = CATRINA's exact spin-orbital one up to the DF error."""
import numpy as np
import pytest
import scipy.linalg

pytest.importorskip("pyscf")


def _water():
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


def test_dfomp2():
    from pyscf.mp import dfmp2
    from catrina import dfomp2 as D, oomp2 as O
    mf = _water()
    d = D.DFOMP2(mf)
    m = dfmp2.DFMP2(mf)
    m.with_df.auxbasis = d.auxbasis
    m.kernel()
    assert d.energy(mf.mo_coeff)["e_tot"] == pytest.approx(m.e_tot, abs=1e-9)
    o, n = d.nocc, mf.mo_coeff.shape[1]
    k = np.zeros((n, n))
    k[o:, :o] = np.random.default_rng(1).normal(size=(n - o, o)) * 0.05
    C = mf.mo_coeff @ scipy.linalg.expm(k - k.T)
    g = d.energy(C, want_grad=True)["gradient"]
    for a, i in ((o, 0), (o + 2, 3), (n - 1, o - 1)):
        e = []
        for s in (1, -1):
            kk = np.zeros((n, n))
            kk[a, i] = s * 1e-4
            e.append(d.energy(C @ scipy.linalg.expm(kk - kk.T))["e_tot"])
        assert g[a, i] == pytest.approx((e[0] - e[1]) / 2e-4, abs=1e-8)
    r = d.run()
    so = O.from_mf(mf).omp2()
    df_err = d.energy(mf.mo_coeff)["e_tot"] - O.from_mf(mf).energy(*O.from_mf(mf).C0)["e_tot"]
    assert abs((r["e_tot"] - so["e_tot"]) - df_err) < 2e-6


def test_pyscf_pprpa_equals_catrina():
    from pyscf.pprpa.rpprpa_direct import RppRPADirect
    from catrina import pprpa as R
    mf = _water()
    p = RppRPADirect(mf, auxbasis="cc-pvqz-ri")
    p.verbose = 0
    assert p.get_correlation() == pytest.approx(R.pprpa(mf)["e_corr"], abs=1e-5)
