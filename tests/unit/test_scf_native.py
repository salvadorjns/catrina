"""CATRINA's own SCF (scf_native, scf_dirac) and low-rank integrals (integrals_lowrank) against PySCF."""
import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, scf, dft, df, lib

from catrina import integrals_lowrank as lr
from catrina.scf_native import NativeSCF
from catrina.scf_dirac import DiracSCF

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def water():
    return gto.M(atom=WATER, basis="cc-pvdz", verbose=0)


@pytest.fixture(scope="module")
def nh2():
    return gto.M(atom="N 0 0 0; H 0 0.8 0.6; H 0 -0.8 0.6", basis="6-31g*", spin=1, verbose=0)


@pytest.mark.parametrize("tau", [1e-4, 1e-6, 1e-8])
def test_cholesky_error_bound(water, tau):
    L, info = lr.cholesky_eri(water, tau)
    err = np.abs(lr.eri_from_vectors(L) - water.intor("int2e")).max()
    assert err <= tau * (1 + 1e-6)
    assert info["n_vectors"] < info["n_pairs"]


def test_density_fitting_equals_pyscf(water):
    L, _ = lr.density_fitting(water, "cc-pvdz-jkfit")
    ref = df.DF(water, auxbasis="cc-pvdz-jkfit"); ref.build()
    Lr = lib.unpack_tril(ref._cderi)
    assert np.abs(lr.eri_from_vectors(L) - lr.eri_from_vectors(Lr)).max() < 1e-10


def test_spinor_mo_integrals_from_vectors(water):
    L, _ = lr.cholesky_eri(water, 1e-10)
    mf = scf.GHF(water); mf.kernel()
    C = mf.mo_coeff.astype(complex)
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(C.shape[1],) * 2) + 1j * rng.normal(size=(C.shape[1],) * 2))
    C = C @ q
    n = water.nao
    g = water.intor("int2e")
    Ca, Cb = C[:n], C[n:]
    tr = lambda A, B, X, Y: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A.conj(), B, X.conj(), Y, optimize=True)
    exact = tr(Ca, Ca, Ca, Ca) + tr(Cb, Cb, Cb, Cb) + tr(Ca, Ca, Cb, Cb) + tr(Cb, Cb, Ca, Ca)
    assert np.abs(lr.spinor_mo_eri(L, C) - exact).max() < 1e-8


def _ref(m):
    m.conv_tol = 1e-12
    return m.kernel()


def test_rhf_uhf_ghf(water, nh2):
    assert abs(NativeSCF(water, "rhf").kernel().e_tot - _ref(scf.RHF(water))) < 1e-9
    u = scf.UHF(nh2); eu = _ref(u)
    r = NativeSCF(nh2, "uhf").kernel()
    assert r.converged and abs(r.e_tot - eu) < 1e-9 and abs(r.s2 - u.spin_square()[0]) < 1e-6
    g = NativeSCF(nh2, "ghf").kernel()
    assert g.converged and abs(g.e_tot - eu) < 1e-9 and abs(g.s2 - r.s2) < 1e-6


@pytest.mark.parametrize("xc", ["lda,vwn", "pbe", "b3lyp", "tpss", "camb3lyp"])
def test_rks_functionals(water, xc):
    m = dft.RKS(water, xc=xc); m.grids.level = 3
    assert abs(NativeSCF(water, "rks", xc=xc).kernel().e_tot - _ref(m)) < 1e-9


def test_uks_and_collinear_gks(nh2):
    u = dft.UKS(nh2, xc="b3lyp"); eu = _ref(u)
    r = NativeSCF(nh2, "uks", xc="b3lyp").kernel()
    g = NativeSCF(nh2, "gks", xc="b3lyp").kernel()
    assert abs(r.e_tot - eu) < 1e-9 and abs(g.e_tot - eu) < 1e-9


def test_x2c_one_electron(water):
    m = scf.RHF(water).sfx2c1e(); m.with_x2c.xuncontract = True
    assert abs(NativeSCF(water, "rhf", "sfx2c1e").kernel().e_tot - _ref(m)) < 1e-9
    m = scf.GHF(water).x2c1e(); m.with_x2c.xuncontract = True
    assert abs(NativeSCF(water, "ghf", "x2c1e").kernel().e_tot - _ref(m)) < 1e-9


def test_df_and_cd_scf(water):
    m = scf.RHF(water).density_fit(auxbasis="cc-pvdz-jkfit")
    assert abs(NativeSCF(water, "rhf", two_electron="df", auxbasis="cc-pvdz-jkfit").kernel().e_tot - _ref(m)) < 1e-9
    e_exact = _ref(scf.RHF(water))
    assert abs(NativeSCF(water, "rhf", two_electron="cd", cd_tau=1e-8).kernel().e_tot - e_exact) < 1e-7


def test_four_component_dhf_dks():
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    assert abs(DiracSCF(mol).kernel() - _ref(scf.DHF(mol))) < 1e-9
    assert abs(DiracSCF(mol, xc="b3lyp").kernel() - _ref(dft.DKS(mol, xc="b3lyp"))) < 1e-9


@pytest.mark.slow
def test_x2c_gold_hydride():
    """Heavy element: AuH (Au dyall-v2z, H cc-pVDZ, Gaussian nuclei), X2C-1e GHF against PySCF (about 10 min)."""
    from catrina import molecule as cm
    from catrina.native import build_pyscf_molecule
    m = cm.Molecule(symbols=["Au", "H"], coords_bohr=np.array([[0, 0, 0], [0, 0, 1.524 / 0.52917721092]]))
    mol, _, _ = build_pyscf_molecule(m, "dyall-v2z; H=cc-pVDZ", finite_nucleus=True)
    r = NativeSCF(mol, "ghf", "x2c1e").kernel()
    ref = scf.GHF(mol).x2c1e(); ref.with_x2c.xuncontract = True     # CATRINA decouples in the primitive basis
    assert r.converged and abs(r.e_tot - _ref(ref)) < 1e-8


def test_density_fitting_heavy_all_electron_atom():
    """RI with the default auxiliary basis for an all-electron heavy atom: the def2 fitting sets of Rb-Rn were made
    for ECPs and collapsed SbH3/x2c-SVPall by 83 Eh; 'auto' uses an even-tempered set for Sb."""
    from pyscf import gto
    from catrina.scf_native import NativeSCF
    from catrina.integrals_lowrank import resolve_auxbasis
    mol = gto.M(atom="Sb 0 0 0; H 1.414282 0 -0.955853; H -0.707141 1.224804 -0.955853; "
                     "H -0.707141 -1.224804 -0.955853", basis={"Sb": "x2c-svpall", "H": "x2c-svpall"}, verbose=0)
    aux = resolve_auxbasis(mol, "auto")
    assert isinstance(aux, dict) and aux["H"] == "def2-universal-jkfit" and not isinstance(aux["Sb"], str)
    e0 = NativeSCF(mol, "rhf", "nr").kernel().e_tot
    e1 = NativeSCF(mol, "rhf", "nr", two_electron="df").kernel().e_tot
    assert abs(e1 - e0) < 1e-3
