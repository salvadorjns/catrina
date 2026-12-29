"""OMP2 and RMP2: exact orbital gradient, MP2 at the HF orbitals, variational lowering, PySCF ROMP2."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def _water():
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


def test_functional_is_mp2_at_hf_orbitals_and_the_gradient_is_exact():
    from pyscf import mp
    from catrina import oomp2 as O
    mf = _water()
    so = O.from_mf(mf)
    assert so.energy(*so.C0)["e_tot"] == pytest.approx(mp.MP2(mf).run().e_tot, abs=1e-8)
    x0 = np.random.default_rng(1).normal(size=2 * so.na * (so.n - so.na)) * 0.05
    so.C0 = so.orbitals(x0)
    r = so.energy(*so.C0, want_grad=True)
    assert r["check_energy"] == pytest.approx(r["e_tot"], abs=1e-10)
    g = so.grad_vector(r["gradient"])
    for k in (0, 17, 40, 70):
        e = [so.energy(*so.orbitals(np.eye(len(x0))[k] * s * 1e-4))["e_tot"] for s in (1, -1)]
        assert g[k] == pytest.approx((e[0] - e[1]) / 2e-4, abs=1e-7)


def test_omp2_lowers_mp2_and_does_not_depend_on_the_start():
    from catrina import oomp2 as O
    mf = _water()
    so = O.from_mf(mf)
    e_mp2 = so.energy(*so.C0)["e_tot"]
    r = so.omp2()
    so2 = O.from_mf(mf)
    so2.C0 = so2.orbitals(np.random.default_rng(2).normal(size=2 * so2.na * (so2.n - so2.na)) * 0.05)
    r2 = so2.omp2()
    assert r["e_tot"] < e_mp2 and abs(r["e_tot"] - r2["e_tot"]) < 1e-8
    assert r["e_ref"] > mf.e_tot                                    # the reference is no longer the HF one


def test_rmp2_matches_pyscf_romp2():
    from pyscf import gto, scf
    from pyscf.mp import romp2
    from catrina import oomp2 as O
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g*", spin=1, verbose=0)
    ro = scf.ROHF(mol).run(conv_tol=1e-12)
    assert O.rmp2(ro)["e_corr"] == pytest.approx(romp2.ROMP2(ro).run().e_corr, abs=1e-9)
