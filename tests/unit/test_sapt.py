"""SAPT0 against Psi4 (water dimer, aug-cc-pVDZ, Psi4 manual output: density fitting, frozen core) term by term,
plus the identities and the dispersion asymptote."""
import numpy as np
import pytest

pytest.importorskip("pyscf")

W = [("O", (-1.551007, -0.114520, 0.0)), ("H", (-1.934259, 0.762503, 0.0)), ("H", (-0.599677, 0.040712, 0.0)),
     ("O", (1.350625, 0.111469, 0.0)), ("H", (1.680398, -0.373741, -0.758561)), ("H", (1.680398, -0.373741, 0.758561))]
PSI4 = {"elst10": -13.37542977, "exch10": 11.21822294, "exch10_s2": 11.13802706, "ind20_resp": -4.57530818,
        "exch_ind20_resp": 2.47828501, "delta_hf": -1.43239563, "disp20": -3.54291925, "exch_disp20": 0.64545587,
        "e_int_hf": -5.68662563, "sapt0": -8.58408901}                                           # mEh


def test_water_dimer_against_psi4():
    from pyscf import scf
    from catrina import sapt as SP
    r = SP.sapt0_full(W, [0, 1, 2], [3, 4, 5], "aug-cc-pvdz", freeze_core=True)
    for k, ref in PSI4.items():
        assert r[k] * 1000 == pytest.approx(ref, abs=max(0.012, 3e-3 * abs(ref))), k   # DF error of Psi4
    assert r["elst10"] + r["exch10"] + r["ind20_resp"] + r["exch_ind20_resp"] + r["delta_hf"] == pytest.approx(
        r["e_int_hf"], abs=1e-12)
    A, B, D = r["_mf"]
    Cb = B.mo_coeff[:, B.mo_occ > 0]
    wB = SP._vnuc(D.mol, [3, 4, 5]) + 2 * D.get_jk(D.mol, Cb @ Cb.T)[0]

    def E(lam):
        m = scf.RHF(A.mol)
        h0 = m.get_hcore()
        m.get_hcore = lambda *a, **kw: h0 + lam * wB
        m.conv_tol = 1e-13
        return m.kernel(dm0=A.make_rdm1())
    l = 1e-2
    assert r["ind20_resp_A"] == pytest.approx((E(l) + E(-l) - 2 * E(0)) / (2 * l * l), rel=1e-3)


def test_dispersion_asymptote_of_helium_dimer():
    from catrina import sapt as SP
    ratios = []
    for R in (5.0, 7.0, 9.0):
        r = SP.sapt0([("He", (0, 0, 0)), ("He", (0, 0, R))], [0], [1], "aug-cc-pvtz")
        A = r["_mf"][0]
        a = SP.c6_uchf(A)
        C6 = SP.casimir_polder(a, a)
        ratios.append(r["disp20"] / (-C6 / (R / 0.529177210903) ** 6))
        assert r["disp20"] == pytest.approx(r["mp2_corr_int"], rel=2e-3)
    d = np.array(ratios) - 1
    assert 0 < d[2] < d[1] < d[0] < 0.1
    assert d[1] / d[0] == pytest.approx((5 / 7) ** 2, rel=0.15)
