"""Four-component DHF NMR shielding (restricted magnetic balance, London orbitals; pyscf.prop.nmr.dhf driven by
catrina.nmr4c): exact one-electron Dirac shielding, the nonrelativistic limit, gauge-origin independence and the
catrina-scf --method dhf --nmr route."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf.prop.nmr.dhf")


@pytest.fixture
def keep_linear_dependence():
    """Large even-tempered sets and large c make the small-component overlap nearly singular; PySCF's NMR code
    needs every 4c function, so the zero-eigenvalue removal is switched off for these tests."""
    from pyscf.scf import hf
    old = hf.remove_overlap_zero_eigenvalue
    hf.remove_overlap_zero_eigenvalue = False
    yield
    hf.remove_overlap_zero_eigenvalue = old


def _hydrogenlike(Z, ns=26, npf=20, nd=12, lo=0.02, ratio=2.6):
    from pyscf import gto, scf
    from pyscf.data import elements
    from catrina import nmr4c
    sym = elements.ELEMENTS[Z]
    ex = [lo * ratio ** k * Z ** 2 for k in range(ns)]
    bas = [[0, [e, 1.0]] for e in ex] + [[1, [e, 1.0]] for e in ex[:npf]] + [[2, [e, 1.0]] for e in ex[:nd]]
    mol = gto.M(atom=f"{sym} 0 0 0", basis={sym: bas}, charge=Z - 2, verbose=0)    # point nucleus
    mf = scf.DHF(mol)
    mf.verbose = 0
    mf.get_veff = lambda mol_=None, dm=None, *a, **k: np.zeros_like(np.asarray(dm))   # no electron repulsion
    mf.kernel()
    t = nmr4c.shielding_pyscf(mf, gauge=(0.0, 0.0, 0.0), noninteracting=True)
    return np.trace(t[0]) / 3 * 1e-6 / 2          # two non-interacting 1s electrons: twice the 1s shielding


@pytest.mark.parametrize("Z, tol", [(1, 2e-5), (10, 2e-5), (50, 2e-4)])
def test_exact_dirac_one_electron_shielding(keep_linear_dependence, Z, tol):
    """sigma(1s) of hydrogen-like ions = the closed analytic Dirac formula (Szmytkowski & Stefanska); its
    nonrelativistic limit is Lamb's Z alpha^2 / 3."""
    from catrina import nmr4c
    ref = nmr4c.analytic_hydrogenlike(Z)
    assert nmr4c.analytic_hydrogenlike(1, c=1e6) == pytest.approx(1 / 3e12, rel=1e-9)
    assert _hydrogenlike(Z) == pytest.approx(ref, rel=tol)


def test_nonrelativistic_limit(keep_linear_dependence):
    """HF/cc-pVDZ: the 4c GIAO tensors approach the nonrelativistic GIAO RHF tensors as 1/c^2 (deviation x 1/53
    from c = 137 to 1000 and x 1/100 to 10000; below 1e-3 ppm at c = 1e4)."""
    from pyscf import gto, lib, scf
    from pyscf.prop.nmr import rhf as NR
    from catrina import nmr4c
    mol = gto.M(atom="H 0 0 0; F 0 0 0.9168", basis="cc-pvdz", verbose=0)
    nr = NR.NMR(scf.RHF(mol).run()).kernel()
    c0 = lib.param.LIGHT_SPEED
    dev = []
    try:
        for c in (c0, 1e3, 1e4):
            lib.param.LIGHT_SPEED = c
            mf = scf.DHF(mol)
            mf.verbose = 0
            mf.kernel()
            dev.append(np.abs(nmr4c.shielding_pyscf(mf) - nr).max())
    finally:
        lib.param.LIGHT_SPEED = c0
    assert dev[0] > 1.0                                    # relativity is visible at the true c (F: +2 ppm)
    assert dev[0] / dev[1] == pytest.approx((1e3 / c0) ** 2, rel=0.15)
    assert dev[2] < 1e-3


def test_cli_and_gauge_origin_independence(tmp_path):
    """catrina-scf --method dhf --nmr: CATRINA's DHF state is a solution of PySCF's Fock operator, the tensors are
    unchanged when the molecule is translated (GIAO), and they are above the nonrelativistic ones for F."""
    from catrina import scf_cli
    for name, z0 in (("a", 0.0), ("b", 3.0)):
        (tmp_path / f"{name}.xyz").write_text(f"2\nHF\nH 1.0 0.5 {z0}\nF 1.0 0.5 {z0 + 0.9168}\n")
        assert scf_cli.main([str(tmp_path / f"{name}.xyz"), "--method", "dhf", "--basis", "cc-pvdz", "--nmr",
                             "--outdir", str(tmp_path)]) == 0
    a, b = (json.loads((tmp_path / f"{n}_dhf_scf.json").read_text())["nmr_shielding_ppm"] for n in "ab")
    assert a["consistency"]["fock_offdiagonal"] < 1e-5
    assert np.allclose(a["isotropic"], b["isotropic"], atol=1e-4)
    assert a["isotropic"][1] == pytest.approx(425.64, abs=0.05)
    assert a["isotropic"][0] == pytest.approx(29.61, abs=0.05)


@pytest.fixture(scope="module")
def hf_dhf():
    from pyscf import gto, scf, dft
    mol = gto.M(atom="H 0.3 0 0; F 0.3 0 0.9168", basis="cc-pvdz", verbose=0)
    mf = scf.DHF(mol)
    mf.verbose = 0
    mf.kernel()
    g = dft.gen_grid.Grids(mol)
    g.level = 6
    g.build()
    return mf, g


def test_current_biot_savart_common_origin(hf_dhf):
    """Common gauge origin off the nuclei: Biot-Savart of the basis (RMB) part of the 4c current = the
    diamagnetic tensor, of the coefficient part = the paramagnetic tensor, at both nuclei (analytic integrals vs
    the current on a grid)."""
    from pyscf.data import nist
    from pyscf.prop.nmr import dhf as N
    from catrina import nmr4c
    mf, g = hf_dhf
    O = (0.1, -0.2, 0.7)
    m = N.NMR(mf)
    m.verbose = 0
    m.gauge_orig = O
    mo10 = m.solve_mo1()[0]
    u = nist.ALPHA ** 2 * 1e6
    dia, para = m.dia(gauge_orig=O) * u, m.para(mo10=mo10)[0] * u
    _, Jb, Jc = nmr4c.current_density(mf, g.coords, O, mo10, parts=True)
    for a in range(2):
        R = mf.mol.atom_coord(a)
        assert np.abs(nmr4c.biot_savart(Jb, g.coords, g.weights, R) - dia[a]).max() < 1e-4
        assert np.abs(nmr4c.biot_savart(Jc, g.coords, g.weights, R) - para[a]).max() < 1e-4


def test_current_giao_biot_savart_and_translation(hf_dhf):
    """London orbitals: Biot-Savart of the total 4c current = the GIAO shielding tensor; the current at points
    fixed to the molecule does not change when the molecule is moved."""
    from pyscf import gto, scf
    from catrina import nmr4c
    mf, g = hf_dhf
    t = nmr4c.shielding_pyscf(mf)
    J = nmr4c.current_density(mf, g.coords, "giao")
    for a in range(2):
        assert np.abs(nmr4c.biot_savart(J, g.coords, g.weights, mf.mol.atom_coord(a)) - t[a]).max() < 1e-4
    shift = np.array([0.7, -1.1, 2.0])
    mol2 = gto.M(atom=[(mf.mol.atom_symbol(i), mf.mol.atom_coord(i) + shift) for i in range(2)], unit="Bohr",
                 basis="cc-pvdz", verbose=0)
    mf2 = scf.DHF(mol2)
    mf2.verbose = 0
    mf2.kernel()
    P = np.array([[0.9, 0.4, 0.6], [0.2, -0.7, 2.1], [0.5, 0.1, -0.4]])
    J1 = nmr4c.DiracCurrentDensity(mf).tensor(P)
    J2 = nmr4c.DiracCurrentDensity(mf2).tensor(P + shift)
    assert np.abs(J1 - J2).max() < 1e-6 and np.abs(J1).max() > 1e-2


def test_current_nonrelativistic_limit(keep_linear_dependence):
    """Ne/cc-pVDZ, gauge origin at the nucleus: the 4c current goes to CATRINA's nonrelativistic GIAO current as
    1/c^2 (7.8e-3 at c = 137, 1.5e-4 at c = 1000, 1.5e-6 at c = 1e4, for currents of order 3 au)."""
    from pyscf import gto, lib, scf
    from catrina import currents as CU, nmr4c
    from catrina.scf_native import NativeSCF
    mol = gto.M(atom="Ne 0 0 0", basis="cc-pvdz", verbose=0)
    s = NativeSCF(mol, "rhf", "nr", None, conv=1e-11)
    r = s.kernel()
    P = np.array([[0.3, 0.2, 0.5], [0.7, -0.4, 1.1], [-0.6, 0.5, -0.3], [0.1, 0.05, 0.02]])
    Jn = CU.CurrentDensity(s, r).tensor(P)
    c0 = lib.param.LIGHT_SPEED
    dev = []
    try:
        for c in (c0, 1e4):
            lib.param.LIGHT_SPEED = c
            mf = scf.DHF(mol)
            mf.verbose = 0
            mf.kernel()
            dev.append(np.abs(np.transpose(nmr4c.current_density(mf, P, (0, 0, 0)), (1, 2, 0)) - Jn).max())
    finally:
        lib.param.LIGHT_SPEED = c0
    assert 1e-3 < dev[0] < 2e-2 and dev[1] < 1e-5


@pytest.mark.slow
def test_gaunt_breit_response_kernel_against_finite_nuclear_moment():
    """Common-gauge RKB shielding of Ne with the Gaunt and Breit interactions in the SCF and the response kernel:
    the coupled response equals d<h_B>/dm over Kramers-unrestricted DHF+Gaunt/Breit SCFs in a finite nuclear moment
    (the corrections agree to 1e-4 ppm). The correction itself is not basis-converged, so catrina-scf refuses it."""
    import warnings
    warnings.filterwarnings("ignore")
    from pyscf import gto, scf
    from pyscf.data import nist
    from pyscf.scf import dhf as D
    from catrina import nmr4c
    mol = gto.M(atom="Ne 0 0 0", basis="cc-pvdz", verbose=0)
    R = mol.atom_coord(0)
    mol.set_common_origin(R)
    t1 = mol.intor("int1e_cg_sa10sp_spinor", 3)[2]
    with mol.with_rinv_origin(R):
        t01 = mol.intor("int1e_sa01sp_spinor", 3)[2]
    n2c = t1.shape[0]

    def blk(t):
        h = np.zeros((2 * n2c, 2 * n2c), complex)
        h[:n2c, n2c:], h[n2c:, :n2c] = .5 * t, .5 * t.conj().T
        return h
    hB, hm = blk(t1), blk(t01)
    vals = {}
    for inter in ("coulomb", "gaunt", "breit"):
        base = scf.DHF(mol)
        base.with_gaunt, base.with_breit, base.conv_tol = inter != "coulomb", inter == "breit", 1e-12
        base.kernel()
        h0, dm0 = base.get_hcore(), base.make_rdm1()
        ex = []
        for m in (1.0, -1.0):
            mf = D.DHF(mol)
            mf.with_gaunt, mf.with_breit, mf.conv_tol, mf.max_cycle = inter != "coulomb", inter == "breit", 1e-12, 200
            H = h0 + m * nist.ALPHA ** 2 * hm
            mf.get_hcore = lambda *a, H=H: H
            mf.kernel(dm0)
            assert mf.converged
            ex.append(np.einsum("ij,ji", hB, mf.make_rdm1()).real)
        vals[inter] = ((ex[0] - ex[1]) / 2 * 1e6, nmr4c._cg_rkb(base, 0)[2, 2])
    for inter in ("gaunt", "breit"):
        d_ff = vals[inter][0] - vals["coulomb"][0]
        d_an = vals[inter][1] - vals["coulomb"][1]
        assert d_ff == pytest.approx(d_an, abs=1e-4)
    assert vals["gaunt"][1] - vals["coulomb"][1] == pytest.approx(0.0501, abs=2e-3)
