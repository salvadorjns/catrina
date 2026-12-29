"""CBS extrapolation against the exact helium energies, and the counterpoise correction on the water dimer."""
import pytest

from catrina import cbs

# exact nonrelativistic He: -2.903724377 Eh (Pekeris; Drake), Hartree-Fock limit -2.861679996 Eh
HE_EXACT, HE_HF = -2.903724377034, -2.861679995612
HE_CORR = HE_EXACT - HE_HF


def _he(X):
    from pyscf import fci, gto, scf
    b = {3: "cc-pvtz", 4: "cc-pvqz", 5: "cc-pv5z", 6: "cc-pv6z"}[X]
    m = gto.M(atom="He 0 0 0", basis=b, verbose=0)
    mf = scf.RHF(m)
    e = mf.kernel()
    return e, fci.FCI(mf).kernel()[0] - e


def test_formulas_are_exact_for_their_models():
    a, b, ecbs = 0.3, 0.7, -1.234
    pts = {X: (ecbs + b * (X + 1) * 2.718281828459045 ** (-9 * X ** 0.5), -0.2 + a * X ** -3.0) for X in (3, 4)}
    r = cbs.extrapolate(pts)
    assert r["scf_cbs"] == pytest.approx(ecbs, abs=1e-12)
    assert r["corr_cbs"] == pytest.approx(-0.2, abs=1e-12)
    f = {X: ecbs + 0.5 * 2.718281828459045 ** (-1.3 * X) for X in (2, 3, 4)}
    assert cbs.scf_feller(f[2], f[3], f[4]) == pytest.approx(ecbs, abs=1e-12)


def test_helium_full_ci_cbs_recovers_the_exact_correlation_energy():
    pytest.importorskip("pyscf")
    pts = {X: _he(X) for X in (5, 6)}
    r = cbs.extrapolate(pts, scf_scheme="karton-martin")
    err_raw = abs(pts[6][1] - HE_CORR)
    err_cbs = abs(r["corr_cbs"] - HE_CORR)
    assert err_cbs < 5e-5                       # 0.03 mEh from the exact correlation energy
    assert err_cbs < err_raw / 5                # five (in fact nine) times better than cc-pV6Z itself
    assert abs(r["scf_cbs"] - HE_HF) < abs(pts[6][0] - HE_HF)


WATER_DIMER = """O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561"""


def test_counterpoise_water_dimer():
    pytest.importorskip("pyscf")
    from catrina import counterpoise as C
    s = [l.split()[0] for l in WATER_DIMER.split("\n")]
    X = [[float(v) for v in l.split()[1:4]] for l in WATER_DIMER.split("\n")]
    frags = C.parse_fragments("1-3,4-6", 6)
    r1 = C.counterpoise(s, X, frags, "cc-pvdz", "rhf", log=lambda m: None)["scf"]
    r2 = C.counterpoise(s, X, frags, "aug-cc-pvdz", "rhf", log=lambda m: None)["scf"]
    assert r1["bsse"] > 0 and r2["bsse"] > 0                  # variational: ghosts can only lower E_A, E_B
    assert r2["bsse"] < r1["bsse"] / 4                        # diffuse functions remove most of it
    assert abs(r1["dE_cp_kcal"] - r2["dE_cp_kcal"]) < 0.2     # the corrected value is the stable one
    assert abs(r1["dE_uncorrected_kcal"] - r2["dE_uncorrected_kcal"]) > 1.5
    assert -4.0 < r2["dE_cp_kcal"] < -3.3                     # HF hydrogen bond of the water dimer
