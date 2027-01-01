"""MP2-F12/3C(FIX): against Psi4's mp2f12-1 test (which agrees with MPQC4) and against the Ne basis-set limit."""
import numpy as np
import pytest

from pyscf import gto, scf

from catrina import f12

pytestmark = pytest.mark.skipif(f12.library_path() is None, reason="libcint with F12 integrals not built "
                                                                    "(catrina-f12 build)")


def _water():
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0.221664874; H 0 1.430900622 -0.886659498; H 0 -1.430900622 -0.886659498",
                unit="Bohr", basis="cc-pvdz-f12", verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


def test_slater_geminal_integrals_are_exact():
    from pyscf import gto
    a, z = 0.7, 1.3
    mol = gto.M(atom="He 0 0 0", basis={"He": [[0, [a, 1.0]]]}, verbose=0)
    S = mol.intor("int1e_ovlp")[0, 0]
    with f12.f12_integrals():
        mol.set_f12_zeta(z)
        stg = mol.intor("int2e_stg")[0, 0, 0, 0] / S ** 2
        yp = mol.intor("int2e_yp")[0, 0, 0, 0] / S ** 2
    r = np.linspace(1e-9, 30, 300001)
    w = (a / np.pi) ** 1.5 * np.exp(-a * r ** 2) * 4 * np.pi * r ** 2
    assert stg == pytest.approx(np.trapezoid(w * np.exp(-z * r), r), abs=1e-10)
    assert yp == pytest.approx(np.trapezoid(w * np.exp(-z * r) / r, r), abs=1e-7)


def test_water_matches_psi4_and_mpqc():
    mf = _water()
    assert mf.e_tot == pytest.approx(-76.058488530572234, abs=1e-9)
    r = f12.mp2f12(mf, "cc-pvdz-f12-optri", beta=1.0, frozen=1, log=lambda *a: None)
    assert r["e_mp2_corr"] == pytest.approx(-0.24116949213204231, abs=1e-8)
    assert r["e_cabs_singles"] == pytest.approx(-0.0032481493805634775, abs=1e-8)
    # Psi4 fits the Slater geminal with 6 Gaussians; CATRINA uses it exactly: 4e-5 Eh apart
    assert r["e_f12_doubles"] == pytest.approx(-0.055329485400320434, abs=1e-4)


def test_neon_valence_limit():
    from pyscf import gto, scf
    mol = gto.M(atom="Ne 0 0 0", basis="cc-pvtz-f12", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    r = f12.mp2f12(mf, "cc-pvtz-f12-optri", beta=1.0, frozen=1, log=lambda *a: None)
    # frozen-core MP2 limit of Ne is -0.320 Eh; conventional MP2/cc-pVTZ-F12 is 36 mEh short, MP2-F12 about 1 mEh
    assert r["e_mp2_corr"] > -0.29
    assert abs(r["e_corr"] - (-0.3200)) < 2e-3


def test_ccsd_t_f12_decoupled_neon_against_cbs():
    """CCSD(T)+F12 (decoupled, (T*) scaling) for Ne/cc-pVTZ-F12, frozen 1s: the valence correlation (CABS singles
    excluded: they correct HF) lies 2.8 mEh below the CCSD(T)/cc-pV(5,6)Z limit -0.322537 Eh computed with PySCF,
    against 14.6 mEh above for plain CCSD(T)/cc-pVTZ-F12 and 10.9 mEh for CCSD(T)/cc-pV5Z. The overshoot is the
    known bias of the additive scheme (the MP2 basis-set error exceeds the CCSD one)."""
    from pyscf import gto, scf
    mf = scf.RHF(gto.M(atom="Ne 0 0 0", basis="cc-pvtz-f12", verbose=0)).run(conv_tol=1e-11)
    r = f12.mp2f12(mf, "cc-pvtz-f12-optri", beta=1.0, frozen=1, log=lambda *a: None)
    c = f12.ccsd_t_f12(mf, r, frozen=1, log=lambda *a: None)
    val = c["e_corr"] - r["e_cabs_singles"]
    assert c["e_corr"] == pytest.approx(-0.326123919464, abs=2e-7)
    assert -0.3260 < val < -0.3240                      # within 3.5 mEh of the CBS limit, below it
    assert c["triples_scale"] == pytest.approx(1.11965, abs=1e-4)


def test_geminal_doubles_coupling_reduces_to_mp2_f12():
    """The coupling term V + sum_ab C^{kl}_{ab} T^{ab}_{ij} with the MP2 amplitudes passed explicitly gives the
    MP2-F12/3C(FIX) energy exactly (Ne/cc-pVDZ-F12): the CC amplitudes enter the same slot in ccsd_t_f12(coupled)."""
    from pyscf import gto, mp, scf
    mf = scf.RHF(gto.M(atom="Ne 0 0 0", basis="cc-pvdz-f12", verbose=0)).run(conv_tol=1e-11)
    r0 = f12.mp2f12(mf, "cc-pvdz-f12-optri", beta=0.9, frozen=1, log=lambda *a: None)
    m = mp.MP2(mf, frozen=1)
    m.kernel()
    r1 = f12.mp2f12(mf, "cc-pvdz-f12-optri", beta=0.9, frozen=1, log=lambda *a: None, tau=m.t2)
    assert r1["e_f12_doubles"] == pytest.approx(r0["e_f12_doubles"], abs=1e-10)


@pytest.mark.slow
def test_ccsd_f12a_f12b_water_against_knizia_adler_werner_2009():
    """H2O/aug-cc-pVDZ, valence CCSD-F12 correlation, gamma = 1.5: Table I of Knizia, Adler & Werner, J. Chem.
    Phys. 130, 054104 (2009) gives F12a -293.22, F12b -287.27 mEh (their geometry, large RI basis and a 6-Gaussian
    geminal; here the experimental geometry, OptRI and the exact Slater geminal): agreement within 0.5 mEh."""
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0; H 0 0.7569 0.5863; H 0 -0.7569 0.5863", basis="aug-cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    a = f12.ccsd_f12ab(mf, "aug-cc-pvdz-optri", beta=1.5, frozen=1, triples=False, variant="f12a", log=lambda *x: None)
    b = f12.ccsd_f12ab(mf, "aug-cc-pvdz-optri", beta=1.5, frozen=1, triples=False, variant="f12b", log=lambda *x: None)
    assert a["e_corr_ccsd_f12"] * 1e3 == pytest.approx(-293.22, abs=0.5)
    assert b["e_corr_ccsd_f12"] * 1e3 == pytest.approx(-287.27, abs=0.5)
    assert b["dE_f12b_direct"] == pytest.approx(b["e_f12"] - a["e_f12"], abs=1e-9)


def _f12_available():
    from catrina import f12 as _f
    return _f.library_path() is not None


@pytest.mark.skipif(not _f12_available(), reason="F12 libcint not built")
def test_open_shell_code_reproduces_closed_shell_with_spin_flip():
    """Spin-block MP2-F12 (catrina.f12_open) with the spin-flip geminal on an RHF reference = the closed-shell
    spin-adapted code term by term; without the flip (the SP spin-orbital ansatz of open shells) it differs."""
    from catrina import f12_open
    mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="cc-pvdz-f12", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    r = f12.mp2f12(mf, "cc-pvdz-f12-optri", beta=1.0, frozen=1, log=lambda *a: None)
    u = scf.UHF(mol)
    u.mo_coeff, u.mo_occ = np.array([mf.mo_coeff] * 2), np.array([mf.mo_occ / 2] * 2)
    o = f12_open.ump2f12(u, "cc-pvdz-f12-optri", beta=1.0, frozen=1, flip=True, log=lambda *a: None)
    assert abs(o["e_mp2_corr"] - r["e_mp2_corr"]) < 1e-10
    assert abs(o["e_f12_doubles"] - r["e_f12_doubles"]) < 1e-10
    assert abs(o["e_singles"] - r["e_cabs_singles"]) < 1e-10


@pytest.mark.skipif(not _f12_available(), reason="F12 libcint not built")
def test_sfx2c_cabs_singles_recover_the_scf_basis_limit():
    """sfX2C-1e: the CABS singles equal the lowering of the SCF energy from the OBS to OBS + RI (Ar/cc-pVDZ-F12:
    the non-relativistically contracted core is poor for X2C, -82 mEh)."""
    from catrina import f12_open
    m = gto.M(atom="Ar 0 0 0", basis="cc-pvdz-f12", verbose=0)
    mf = scf.RHF(m).sfx2c1e().run(conv_tol=1e-11)
    u = scf.UHF(m)
    u.mo_coeff, u.mo_occ = np.array([mf.mo_coeff] * 2), np.array([mf.mo_occ / 2] * 2)
    o = f12_open.ump2f12(u, "cc-pvdz-f12-optri", frozen=5, flip=True, hamiltonian="sfx2c1e", log=lambda *a: None)
    big, _ = f12._combined(m, "cc-pvdz-f12-optri")
    big.verbose = 0
    b = scf.RHF(big).sfx2c1e()
    dm = np.zeros((big.nao_nr(),) * 2)
    dm[:m.nao_nr(), :m.nao_nr()] = mf.make_rdm1()
    b.kernel(dm0=dm)
    assert o["e_singles"] == pytest.approx(b.e_tot - mf.e_tot, rel=0.02)
