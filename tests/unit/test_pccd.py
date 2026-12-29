"""pCCD and DOCI: DOCI by pair configurations = seniority-zero-masked FCI; pCCD = DOCI for one pair and
within a fraction of a mEh of it for small molecules (Limacher et al. 2013)."""
import pytest

pytest.importorskip("pyscf")


def test_doci_and_pccd():
    from pyscf import gto, scf
    from catrina import pccd as P, truncated_ci as TC
    for atom, basis, tol_mEh in (("H 0 0 0; H 0 0 0.74", "cc-pvdz", 1e-6), ("Li 0 0 0; H 0 0 1.6", "6-31g", 1e-3),
                                 ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "6-31g", 1e-2)):
        mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run()
        d = P.doci(mf)
        ref = TC.kernel(mf, "fci", seniority_zero=True, davidson_q=False)["e_tot"][0]
        assert d["e_tot"] == pytest.approx(ref, abs=1e-9)
        p = P.pccd(mf)
        assert d["e_tot"] <= p["e_tot"] + 1e-9 or abs(p["e_tot"] - d["e_tot"]) < 1e-7
        assert abs(p["e_tot"] - d["e_tot"]) * 1e3 < tol_mEh
