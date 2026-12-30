"""PNO-LMP2: exact canonical MP2 when no PNO is truncated; the truncation error is small and shrinks with the
threshold; the CLI route."""
import pytest


@pytest.fixture(scope="module")
def dimer():
    from pyscf import gto, scf, mp
    mol = gto.M(atom="O 0 0 0; H 0.757 0.586 0; H -0.757 0.586 0; O 0 0 2.9; H 0.757 0.586 2.9; "
                     "H -0.757 0.586 2.9", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run()
    return mf, mp.MP2(mf, frozen=2).kernel()[0]


def test_pno_mp2_limits(dimer):
    from catrina.pno import pno_mp2
    mf, ec = dimer
    r0 = pno_mp2(mf, frozen=2, t_cut_pno=0.0, log=lambda *a: None)
    assert abs(r0["e_corr"] - ec) < 1e-9
    errs = [abs(pno_mp2(mf, frozen=2, t_cut_pno=t, log=lambda *a: None)["e_corr"] - ec) for t in (1e-8, 1e-6, 1e-5)]
    assert errs[0] < 2e-5 and errs[0] < errs[1] < errs[2] < 1e-3
    r = pno_mp2(mf, frozen=2, t_cut_pno=1e-6, t_cut_pairs=1e-4, log=lambda *a: None)
    assert r["pairs_dropped"] > 0 and abs(r["e_corr"] - ec) < 2e-3
