"""DKH1/DKH2, Gaunt/Breit in the own 4c SCF, Fermi nucleus and Uehling potential operators."""
import math

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, lib, scf

from catrina.dkh import dkh_hcore
from catrina.scf_native import NativeSCF, one_electron
from catrina.scf_dirac import DiracSCF
from catrina.validation_radial_dirac import point_nucleus_energy

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def _ion(Z):
    basis = [[0, [e, 1.0]] for e in np.geomspace(1e-2 * Z * Z / 100, 1e9, 60)]
    sym = gto.mole._symbol(Z)
    return gto.M(atom=[[sym, (0, 0, 0)]], basis={sym: basis}, charge=Z - 1, spin=1, verbose=0)


@pytest.mark.parametrize("Z", [20, 50, 80])
def test_dkh_hydrogenic_ordering(Z):
    """DKH1 below and DKH2 above the Dirac energy (odd/even order pattern of DKH theory), DKH2 much closer
    than the nonrelativistic and the DKH1 energy; the second-order term is Hermitian."""
    mol = _ion(Z)
    S = mol.intor("int1e_ovlp")
    e = lambda h: scipy.linalg.eigh(h, S)[0][0]
    ex = point_nucleus_energy(Z, c=lib.param.LIGHT_SPEED)
    d1 = e(dkh_hcore(mol, 1))
    h2, parts = dkh_hcore(mol, 2, return_parts=True)
    d2 = e(h2)
    nr = -Z * Z / 2
    assert d1 < ex < d2
    assert abs(d2 - ex) < 0.05 * abs(nr - ex) and abs(d2 - ex) < abs(d1 - ex)
    assert parts["hermiticity_defect_e2"] < 1e-8          # relative; rounding in a basis reaching 1e9


def test_dkh2_close_to_x2c_for_water():
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    e_x2c = NativeSCF(mol, "rhf", "sfx2c1e").kernel().e_tot
    e_dkh = NativeSCF(mol, "rhf", "dkh2").kernel().e_tot
    # Both are built in the decontracted (primitive) basis. Their one-electron SPECTRA agree (DKH of high order
    # converges to SFX2C eigenvalue by eigenvalue: tests/unit/test_dkh_orders.py), but the two decoupling
    # transformations differ by a unitary rotation inside the electronic space (a product of DKH exponentials is
    # not the single X2C transformation), so the transformed one-electron matrices differ and, with the
    # untransformed electron-electron repulsion and the projection on the contracted functions, the SCF energies
    # differ: 6.3e-4 Eh for water/cc-pVDZ with DKH2, 6.2e-4 Eh even with DKH5. That is the known
    # parametrization dependence of the two-electron picture change, not a truncation error.
    assert abs(e_dkh - e_x2c) < 1e-3


@pytest.mark.parametrize("inter", ["gaunt", "breit"])
def test_dirac_gaunt_breit(inter):
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    e = DiracSCF(mol, interaction=inter).kernel()
    r = scf.DHF(mol); r.with_gaunt = True; r.with_breit = inter == "breit"; r.conv_tol = 1e-11
    assert abs(e - r.kernel()) < 1e-9


def test_gaussian_model_reproduces_nucleus():
    from catrina.nuclear_qed import NuclearModel
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0, nucmod={"O": "G", "H": "G"})
    from catrina import nuclear
    nuclear.apply_to_mole(mol)
    nm = NuclearModel(mol, fermi=False, uehling=False)
    V, W = nm.matrices()
    assert np.abs(V - mol.intor("int1e_nuc")).max() < 1e-10
    assert np.abs(W - mol.intor("int1e_spnucsp")).max() < 1e-8 * np.abs(W).max()


@pytest.mark.slow
@pytest.mark.parametrize("Z,R,ref", [(50, 4.6519, -0.251334 + 0.000674), (80, 5.4648, -0.331025 + 0.006585),
                                   (92, 5.8571, -0.406406 + 0.01822)])
def test_uehling_shift_against_yerokhin_shabaev(Z, R, ref):
    """First-order Uehling shift of the 1s level (radial Dirac, Fermi nucleus) in units of
    mc^2 (alpha/pi)(Z alpha)^4 against Yerokhin & Shabaev, J. Phys. Chem. Ref. Data 44, 033103 (2015), Table II."""
    from scipy.interpolate import CubicSpline
    from catrina import nuclear, nuclear_qed as nq
    from catrina.validation_radial_dirac import energy_for_potential
    c = lib.param.LIGHT_SPEED; bohr = nuclear.PYSCF_BOHR_IN_FM
    cc, aa = nq.fermi_parameters(R)
    rr = np.concatenate([[0.0], np.geomspace(1e-7, 60 * (cc + 10 * aa), 8000)]) / bohr
    rho = nq.fermi_density(rr * bohr, cc, aa) * bohr ** 3
    vn = nq.spherical_potential(rr, rho); sv = CubicSpline(rr, vn)
    VF = lambda r: -Z * float(sv(r)) if r < rr[-1] else -Z / r
    ru = np.geomspace(1e-8, 0.2, 500); uu = nq.uehling_finite(ru, Z, rr, rho)
    su = CubicSpline(np.log(ru), ru * uu)
    U = lambda r: float(su(math.log(r))) / r if r < ru[-1] else 0.0
    e0 = energy_for_potential(Z, VF, -Z * vn[0], R / bohr, c=c, npts=120)
    lam, w = 1e-2, (e0 * 1.001, e0 * 0.999)
    ep = energy_for_potential(Z, lambda r: VF(r) + lam * U(r), -Z * vn[0] + lam * uu[0], R / bohr, c=c, window=w, npts=12)
    em = energy_for_potential(Z, lambda r: VF(r) - lam * U(r), -Z * vn[0] - lam * uu[0], R / bohr, c=c, window=w, npts=12)
    F = (ep - em) / (2 * lam) / (c * c * (1 / c / math.pi) * (Z / c) ** 4)
    assert abs(F - ref) < 2e-4 * abs(ref)


def test_finite_difference_gradient_and_frequencies():
    """Finite-difference nuclear derivatives of CATRINA's own RHF against PySCF's analytic gradient and Hessian,
    and the IR intensities against dipole derivatives from PySCF's own SCF and dipole code."""
    from pyscf.hessian import thermo
    from catrina import electronic_state as es
    from catrina.geometry import Surface, harmonic
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
    s = Surface(mol, es.parse_state_spec("rhf"))
    x = mol.atom_coords()
    r = scf.RHF(mol); r.conv_tol = 1e-12; r.kernel()
    assert np.abs(s.gradient(x).reshape(-1, 3) - r.nuc_grad_method().kernel()).max() < 1e-6
    hv = harmonic(s, x)
    from catrina.geometry import masses
    ref = thermo.harmonic_analysis(mol, r.Hessian().kernel(), mass=masses(mol))     # most abundant isotopes
    assert np.abs(hv["frequencies_cm1"] - np.real(ref["freq_wavenumber"])).max() < 0.5
    # IR: dipole derivative along PySCF's normal modes with PySCF's SCF and dipole
    modes = ref["norm_mode"].reshape(len(ref["freq_wavenumber"]), -1)            # Cartesian displacement / sqrt(amu)
    h = 1e-3
    I = []
    for q in modes:
        mu = []
        for sgn in (1, -1):
            m2 = mol.copy(); m2.set_geom_(x + sgn * h * q.reshape(-1, 3), unit="Bohr")
            rr = scf.RHF(m2); rr.conv_tol = 1e-12; rr.kernel()
            mu.append(rr.dip_moment(unit="au", verbose=0))
        I.append(np.sum(((mu[0] - mu[1]) / (2 * h)) ** 2) * 974.8801118)
    assert np.allclose(np.sort(hv["ir_intensities_km_mol"]), np.sort(I), rtol=2e-3)


def test_fitted_operator_correction_reproduces_libcint():
    """The quadrature correction of the fitted nuclear operators reproduces libcint's Gaussian-charge integrals
    (V and the four <sigma.p V sigma.p> components) when it is given the whole potential."""
    from catrina.nuclear_qed import NuclearModel
    mol = gto.M(atom=[["U", (0, 0, 0)]], basis={"U": [[0, [1e5, 1.0]], [1, [3e4, 1.0]], [1, [2e5, 1.0]]]},
                charge=91, spin=1, verbose=0)
    nm = NuclearModel(mol, fermi=False)
    zeta = nm.terms[0][0][0]
    nm.potential = lambda ia, r: 0 * r
    dV, dW = nm._correction(0, r_cut=0.2)
    with mol.with_rinv_at_nucleus(0):
        with mol.with_rinv_zeta(zeta):
            V = -92 * mol.intor("int1e_rinv"); W = -92 * mol.intor("int1e_sprinvsp")
    assert np.abs(dV - V).max() < 1e-9 * np.abs(V).max() and np.abs(dW - W).max() < 1e-8 * np.abs(W).max()


@pytest.mark.slow
def test_fermi_nucleus_in_basis_against_radial_dirac():
    """U91+ 1s with the Fermi nucleus and the Uehling potential: four-component Gaussian basis (own DHF, fitted
    + corrected operators) against the radial Dirac equation with the same potential (agreement 7e-8 Eh)."""
    from catrina.nuclear_qed import NuclearModel
    from catrina.validation_radial_dirac import energy_for_potential
    basis = [[0, [e, 1.0]] for e in np.geomspace(0.5, 3e9, 50)]
    mol = gto.M(atom=[["U", (0, 0, 0)]], basis={"U": basis}, charge=91, spin=1, verbose=0)
    nm = NuclearModel(mol, fermi=True, uehling=True, r_rms_fm={"U": 5.8571})
    e = DiracSCF(mol, nuclear_model=nm).kernel()
    V = lambda r: float(nm.exact_potential(0, np.array([r]))[0])
    er = energy_for_potential(92, V, float(nm.exact_potential(0, np.array([1e-12]))[0]), nm.r_nuc[0],
                              c=lib.param.LIGHT_SPEED, npts=120)
    assert abs(e - er) < 1e-6


def test_dks_gaunt_breit_equal_pyscf():
    from pyscf import dft
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    for inter in ("gaunt", "breit"):
        e = DiracSCF(mol, xc="b3lyp", interaction=inter).kernel()
        r = dft.DKS(mol, xc="b3lyp"); r.with_gaunt = True; r.with_breit = inter == "breit"; r.conv_tol = 1e-11
        assert abs(e - r.kernel()) < 1e-8


def test_isotopic_frequencies():
    """D2O against H2O from the same Hessian: masses from the isotope table, frequencies equal to PySCF's harmonic
    analysis with the same masses."""
    from pyscf.hessian import thermo
    from catrina import electronic_state as es
    from catrina.geometry import Surface, harmonic, masses
    mol = gto.M(atom=WATER, basis="sto-3g", verbose=0)
    s = Surface(mol, es.parse_state_spec("rhf"))
    x = mol.atom_coords()
    d = harmonic(s, x, with_ir=False, mass_numbers={1: 2, 2: 2})
    assert abs(d["masses_u"][1] - 2.01410177812) < 1e-10
    r = scf.RHF(mol); r.conv_tol = 1e-12; r.kernel()
    ref = thermo.harmonic_analysis(mol, r.Hessian().kernel(), imaginary_freq=False,
                                   mass=np.array(masses(mol, {1: 2, 2: 2})))
    assert np.abs(np.sort(d["frequencies_cm1"]) - np.sort(np.real(ref["freq_wavenumber"]))).max() < 0.5
