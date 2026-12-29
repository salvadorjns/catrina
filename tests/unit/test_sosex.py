"""RPA + SOSEX through ring CCD: plasmon identity, Riccati residual, no one-electron self-correlation,
second-order limit = MP2."""
import pytest

pytest.importorskip("pyscf")


def test_ring_ccd_rpa_and_sosex():
    from pyscf import gto, mp, scf
    from catrina import sosex as S
    mf = scf.RHF(gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0)).run()
    r = S.ring_ccd(mf)
    assert r["riccati_residual"] < 1e-10 and r["e_drpa"] == pytest.approx(r["e_plasmon"], abs=1e-10)
    assert r["e_drpa"] < r["e_rpa_sosex"] < 0
    e1, e2 = (S.ring_ccd(mf, scale=l)["e_rpa_sosex"] / l ** 2 for l in (1e-2, 5e-3))
    assert 2 * e2 - e1 == pytest.approx(mp.MP2(mf).run().e_corr, abs=2e-5)       # Richardson to lambda -> 0
    h = scf.UHF(gto.M(atom="H 0 0 0", basis="cc-pvdz", spin=1, verbose=0)).run()
    rh = S.ring_ccd(h)
    assert rh["e_drpa"] < -1e-3 and abs(rh["e_rpa_sosex"]) < 1e-12
